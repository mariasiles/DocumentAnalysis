"""
layer_evolution.py — ¿En que CAPA del ViTSTR emerge el CONTENIDO (las letras)?
Pasa ~8000 recortes por el ViTSTR una sola vez y, con hooks en los 12 bloques, captura la
representacion en CADA capa. Por capa mide la SEÑAL DE CONTENIDO: % de recortes cuyo vecino
mas cercano (coseno) dice el MISMO texto (etiqueta = TRIDIS). Curva creciente => el contenido
de las letras aparece en las capas profundas. Figura estilo paper: layer_evolution.pdf/.png
Uso: CUDA_VISIBLE_DEVICES=2 python3 layer_evolution.py
"""
import sys, pickle, glob, os, re, random
sys.path.insert(0,'/home/msiles/project/ODAOCR')
import numpy as np, torch
import torchvision.transforms as TT
from PIL import Image
from collections import Counter
from sklearn.preprocessing import normalize
from constructors import prepare_model
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'
CKPT=f'{_ROOT}/models/hw_expert_from_funsd.pt'; DEV='cuda:0'
N_TARGET=20000; BATCH=64; SEQ=25
random.seed(0)
def norm_txt(s): return re.sub(r'[^a-záéíóúñ]','',s.lower().strip())

# ---------- modelo + hooks en los 12 bloques ----------
print('Cargando ViTSTR...',flush=True)
vit=prepare_model(5344,device=DEV,load_checkpoint=True,checkpoint_name=CKPT); vit.eval()
blocks=dict(vit.named_modules())['encoder.model.module.vitstr.blocks']
L=len(blocks); print(f'  {L} bloques',flush=True)
_cap={}
def mk(i):
    def hook(m,inp,out): _cap[i]=out.detach()      # out: [B,197,768]
    return hook
for i,blk in enumerate(blocks): blk.register_forward_hook(mk(i))

_to=TT.Compose([TT.PILToTensor(), lambda x:(x-x.min())/max(float(x.max()-x.min()),0.01)])
def prep(pil):
    im=pil.convert('L'); r=min(200/im.width,50/im.height)
    w=max(1,int(im.width*r)); h=max(1,int(im.height*r)); im=im.resize((w,h),Image.LANCZOS)
    cv=Image.new('L',(200,50),255); cv.paste(im,(0,0)); cv=cv.resize((224,224)).convert('RGB')
    return _to(cv)

# ---------- recolectar recortes (imagen + texto TRIDIS alineados) ----------
print('Recolectando recortes...',flush=True)
imgs=[]; txt=[]; vols=[]
dirs=sorted(glob.glob(f'{B}/0*/')); random.shuffle(dirs)
for d in dirs:
    fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
    if not (os.path.exists(fp) and os.path.exists(sp)): continue
    try: f=pickle.load(open(fp,'rb')); s=pickle.load(open(sp,'rb'))
    except: continue
    if 'imgs' not in f or len(s)!=len(f['imgs']): continue
    v=os.path.basename(d.rstrip('/'))
    for im,t in zip(f['imgs'],s):
        tt=norm_txt(t)
        if len(tt)>=3:
            imgs.append(im); txt.append(tt); vols.append(v)
    if len(imgs)>=N_TARGET: break
txt=np.array(txt); vols=np.array(vols)
print(f'  recortes: {len(imgs)} | textos unicos: {len(set(txt))} | volumenes: {len(set(vols))}',flush=True)

# ---------- forward por lotes: capturar las 12 capas (primeros 25 tokens, aplanados) ----------
feats=[[] for _ in range(L)]
with torch.no_grad():
    for b0 in range(0,len(imgs),BATCH):
        batch=torch.stack([prep(x if isinstance(x,Image.Image) else Image.fromarray(np.asarray(x).astype('uint8'))) for x in imgs[b0:b0+BATCH]]).to(DEV)
        vit({'full_images':batch})
        for i in range(L):
            v=_cap[i][:, :SEQ, :].reshape(_cap[i].shape[0],-1).float().cpu().half()  # [B,19200] fp16
            feats[i].append(v)
        if (b0//BATCH)%20==0: print(f'  {b0+batch.shape[0]}/{len(imgs)}',flush=True)
feats=[torch.cat(fl,0) for fl in feats]   # L tensores [N,19200] fp16 en CPU

# ---------- metricas por capa: NN mismo-texto + DIFERENCIA DE COSENO (mismo - distinto) ----------
c=Counter(txt.tolist()); rep=np.array([c[t]>=2 for t in txt])
print(f'  recortes con texto repetido: {rep.sum()}',flush=True)
# pares para la diferencia de coseno (fijos entre capas -> comparacion justa)
rng=np.random.default_rng(0)
byt={}
for i,t in enumerate(txt): byt.setdefault(t,[]).append(i)
same_pairs=[]
for t,ids in byt.items():
    if len(ids)>=2:
        for _ in range(min(5,len(ids))):
            a,b=random.sample(ids,2); same_pairs.append((a,b))
same_pairs=np.array(same_pairs)[:20000]
dp=rng.integers(0,len(txt),(20000,2)); diff_pairs=dp[txt[dp[:,0]]!=txt[dp[:,1]]]
acc=[]; hit5=[]; hit10=[]; gap=[]; cos_same=[]; cos_diff=[]
repi=np.where(rep)[0]
for i in range(L):
    X=torch.tensor(normalize(feats[i].float().numpy()),device=DEV)
    S=X@X.T; S.fill_diagonal_(-2)
    top10=torch.topk(S,10,dim=1).indices.cpu().numpy()          # 10 vecinos mas cercanos
    a =np.mean([txt[top10[q,0]]==txt[q] for q in repi])*100                       # top-1
    h5=np.mean([txt[q] in set(txt[top10[q,:5]]) for q in repi])*100               # ¿mismo texto en top-5?
    h10=np.mean([txt[q] in set(txt[top10[q,:10]]) for q in repi])*100             # ¿en top-10?
    acc.append(a); hit5.append(h5); hit10.append(h10)
    def mc(p):
        A=X[torch.tensor(p[:,0],device=DEV)]; Bb=X[torch.tensor(p[:,1],device=DEV)]
        return float((A*Bb).sum(1).mean())
    cs=mc(same_pairs); cd=mc(diff_pairs); cos_same.append(cs); cos_diff.append(cd); gap.append(cs-cd)
    print(f'  capa {i+1:2d} | top1={a:.1f}% top5={h5:.1f}% top10={h10:.1f}% | gap={cs-cd:.3f}',flush=True)

# ---------- figura estilo paper ----------
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif','Times New Roman'],
    'font.size':10,'axes.titlesize':11,'mathtext.fontset':'cm','pdf.fonttype':42,'ps.fonttype':42})
xs=np.arange(1,L+1)
fig,ax=plt.subplots(figsize=(5.4,3.6))
ax.plot(xs,acc,'-o',color='#DDAA33',lw=2,ms=6,zorder=3)
for x,y in zip(xs,acc): ax.annotate(f'{y:.0f}',(x,y),textcoords='offset points',xytext=(0,8),ha='center',fontsize=7,color='#8a6a1f')
ax.set_xticks(xs); ax.set_xlabel('ViTSTR encoder layer (depth)')
ax.set_ylabel('Same-text nearest-neighbour (%)')
ax.grid(axis='y',color='0.9',lw=0.8,zorder=0)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.set_title('Textual content emerges in deeper layers\n(higher = crops with same text cluster together)')
fig.tight_layout()
fig.savefig('layer_evolution.pdf',bbox_inches='tight'); fig.savefig('layer_evolution.png',dpi=200,bbox_inches='tight')

# figura 2: diferencia de coseno (mismo - distinto texto)
fig2,ax2=plt.subplots(figsize=(5.4,3.6))
ax2.plot(xs,gap,'-o',color='#33488E',lw=2,ms=6,zorder=3)
for x,y in zip(xs,gap): ax2.annotate(f'{y:.2f}',(x,y),textcoords='offset points',xytext=(0,8),ha='center',fontsize=7,color='#22305e')
ax2.set_xticks(xs); ax2.set_xlabel('ViTSTR encoder layer (depth)')
ax2.set_ylabel(r'$\cos$(same text) $-$ $\cos$(different text)')
ax2.grid(axis='y',color='0.9',lw=0.8,zorder=0)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
ax2.set_title('Textual content emerges in deeper layers\n(cosine gap between same- vs different-text crops)')
fig2.tight_layout()
fig2.savefig('layer_evolution_cosgap.pdf',bbox_inches='tight'); fig2.savefig('layer_evolution_cosgap.png',dpi=200,bbox_inches='tight')
# figura 3: DOS lineas -> cos(mismo texto) y cos(distinto texto)
fig3,ax3=plt.subplots(figsize=(5.4,3.6))
ax3.plot(xs,cos_same,'-o',color='#DDAA33',lw=2,ms=6,label='Same text',zorder=3)
ax3.plot(xs,cos_diff,'-s',color='#33488E',lw=2,ms=5,label='Different text',zorder=3)
ax3.fill_between(xs,cos_diff,cos_same,color='#DDAA33',alpha=0.12,zorder=1)
ax3.set_xticks(xs); ax3.set_xlabel('ViTSTR encoder layer (depth)')
ax3.set_ylabel('Mean cosine similarity')
ax3.grid(axis='y',color='0.9',lw=0.8,zorder=0)
ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)
ax3.legend(frameon=False,loc='upper left')
ax3.set_title('Same-text crops grow more similar with depth\n(gap = textual content captured by the layer)')
fig3.tight_layout()
fig3.savefig('layer_evolution_twolines.pdf',bbox_inches='tight'); fig3.savefig('layer_evolution_twolines.png',dpi=200,bbox_inches='tight')

pickle.dump(dict(layers=list(xs),acc=acc,gap=gap,cos_same=cos_same,cos_diff=cos_diff),open('layer_evolution.pkl','wb'))
print('FIN -> layer_evolution*.pdf/.png',flush=True)
