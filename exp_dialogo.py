"""
exp_dialogo.py  —  Experimento tutor: ¿TRAZO o NOMBRES?
Entrena el encoder KEEPER (AP + hard-neg + grafos-pagina) y evalua las paginas de TEST usando
PALABRAS DEL DIALOGO (kraken segmenta -> palabras por huecos), NO los nombres. Cada palabra =
un nodo (ViTSTR 19200) -> encoder -> vector -> retrieval contra la galeria de train (NOMBRES).

  Si acierta el libro con palabras de dialogo (contenido != nombres) -> es el TRAZO (estilo de mano).
  Si se hunde -> dependia de los NOMBRES.
NO guarda imagenes. Procesa un volumen cada vez (memoria acotada). Lee las paginas binarizadas
directas del dataset compartido /data/123-1/datasets/AnyScript/binarized (fuente canonica, completa).
Uso: CUDA_VISIBLE_DEVICES=1 python3 exp_dialogo.py     (MAXW=15 palabras/pagina)
"""
import sys, tarfile, io, pickle, glob, os, random
sys.path.insert(0,'/home/msiles/project/ODAOCR')
import numpy as np
import torch, torch.nn as nn
import torchvision.transforms as TT
from PIL import Image
from collections import Counter, defaultdict
from sklearn.preprocessing import normalize
from constructors import prepare_model
from kraken import blla
from kraken.lib import vgsl

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
IMG_DIR='/data/123-1/datasets/AnyScript/binarized'   # fuente canonica (6462 vols), reemplaza al zip truncado
SEG_MODEL='/data/113-1/users/msiles/envs/vllm/lib/python3.11/site-packages/kraken/blla.mlmodel'
CKPT=f'{_ROOT}/models/hw_expert_from_funsd.pt'
DEV='cuda:0'; TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; MAXP=6; SEED=0
MAXW=int(os.environ.get('MAXW','15'))      # max palabras (random) por pagina
SHARD=int(os.environ.get('SHARD','0')); NSHARD=int(os.environ.get('NSHARD','1'))  # reparto en N GPUs (par/impar)
VOL_DESDE=int(os.environ.get('VOL_DESDE','0')); VOL_HASTA=int(os.environ.get('VOL_HASTA','0'))  # rango de volumenes (0,0=todos)
MIN_W=45; MIN_TINTA=120; MIN_H=18; GAP=10
def pn(p): return int(p.split('_')[-1].split('.')[0])
def norm1(v): return v/(np.linalg.norm(v)+1e-6)

# ---------- ViTSTR (re-extraer palabras) ----------
print('Cargando ViTSTR...',flush=True)
vit=prepare_model(5344,device=DEV,load_checkpoint=True,checkpoint_name=CKPT); vit.eval()
_to=TT.Compose([TT.PILToTensor(), lambda x:(x-x.min())/max(float(x.max()-x.min()),0.01)])
_hk={}; vit.encoder.register_forward_hook(lambda m,i,o:_hk.__setitem__('f',o['features'].detach().cpu()))
@torch.no_grad()
def extract(pil):
    im=pil.convert('L'); r=min(200/im.width,50/im.height)
    w=max(1,int(im.width*r)); h=max(1,int(im.height*r)); im=im.resize((w,h),Image.LANCZOS)
    cv=Image.new('L',(200,50),255); cv.paste(im,(0,0)); cv=cv.resize((224,224)).convert('RGB')
    vit({'full_images':_to(cv)[None].to(DEV)}); return _hk['f'].squeeze(1).flatten().numpy().astype(np.float32)

# ---------- kraken -> palabras ----------
print('Cargando kraken...',flush=True)
segm=vgsl.TorchVGSLModel.load_model(SEG_MODEL)
def palabras_de_pagina(img):
    try: seg=blla.segment(img,model=segm,device=DEV)   # kraken en GPU (no CPU)
    except Exception: return []
    out=[]
    for l in seg.lines:
        try: pts=np.array(l.boundary); x0,y0=pts.min(0); x1,y1=pts.max(0)
        except Exception: continue
        x0,y0,x1,y1=int(x0),int(y0),int(x1),int(y1)
        if x1-x0<MIN_W or y1-y0<MIN_H: continue
        crop=img.crop((x0,y0,x1,y1)); a=np.asarray(crop); cols=(a<128).sum(0)>0
        ini=None; bl=0; seg_=[]
        for x,c in enumerate(cols):
            if c:
                if ini is None: ini=x
                bl=0
            else:
                if ini is not None:
                    bl+=1
                    if bl>=GAP:
                        if x-bl-ini>=MIN_W: seg_.append((ini,x-bl))
                        ini=None
        if ini is not None and len(cols)-ini>=MIN_W: seg_.append((ini,len(cols)))
        for a0,a1 in seg_:
            w=crop.crop((a0,0,a1,crop.height))
            if int((np.asarray(w)<128).sum())>=MIN_TINTA: out.append(w)
    return out

# ---------- datos + entrenar encoder (idéntico al keeper) ----------
def load(path):
    gs=pickle.load(open(path,'rb')); out=[]
    for g in gs:
        nod=np.asarray(g['nodos'],np.float32); nod=normalize(nod) if len(nod) else nod
        out.append(dict(vol=g['vol'],nod=nod.astype(np.float32)))
    return out
print('Cargando grafos...',flush=True)
train=load(f'{G}/train_graphs.pkl')
DIN=train[0]['nod'].shape[1]
by_book=defaultdict(list)
for g in train:
    if len(g['nod'])>=1: by_book[g['vol']].append(g)
for v,lst in pickle.load(open(f'{G}/_cache_pagegraphs_MAXP{MAXP}.pkl','rb')).items():
    if v in by_book:
        for nod in lst: by_book[v].append(dict(vol=v,nod=nod))
books=[b for b,l in by_book.items() if len(l)>=2]
random.seed(SEED); random.shuffle(books); tr_b=books
def T_nod(g): return torch.as_tensor(g['nod'],device=DEV)
lib_vol=np.array([g['vol'] for g in train]); libs_por_vol=Counter(lib_vol)
def p10n(t10,v):
    R=libs_por_vol.get(v,0); return int((t10==v).sum())/min(10,R) if R>0 else 0.0
bkeys=[b for b in tr_b if len(by_book[b])>=2]; bv=[]
for b in bkeys: bv.append(norm1(np.concatenate([g['nod'] for g in by_book[b]],0).mean(0)))
BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
def hard_batch(a):
    idx=torch.topk(BV@BV[a],min(N_BOOKS,len(bkeys))).indices.cpu().numpy(); return [bkeys[i] for i in idx]
class GraphEnc(nn.Module):
    def __init__(s,din,d):
        super().__init__(); s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0); return v/(v.norm()+1e-6)
def smooth_ap_loss(V,bid):
    M=V.shape[0]; S=V@V.T; same=(bid.view(-1,1)==bid.view(1,-1)); eye=torch.eye(M,dtype=torch.bool,device=DEV)
    pos=same&~eye; Gm=torch.sigmoid((S.unsqueeze(1)-S.unsqueeze(2))/TAU); ar=torch.arange(M,device=DEV)
    keep=torch.ones(M,M,M,device=DEV); keep[:,ar,ar]=0; keep[ar,:,ar]=0; Gm=Gm*keep
    ra=1+Gm.sum(2); rp=1+(Gm*pos.unsqueeze(1).float()).sum(2); pf=pos.float(); den=pf.sum(1); val=den>0
    if val.sum()==0: return None
    return 1-(((rp/ra)*pf).sum(1)/(den+1e-6))[val].mean()
print('Entrenando encoder...',flush=True)
torch.manual_seed(SEED); enc=GraphEnc(DIN,DIM).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
for ep in range(EPOCHS):
    random.shuffle(bkeys)
    for _ in range(max(1,len(bkeys)//N_BOOKS)):
        bks=hard_batch(random.randrange(len(bkeys)))
        if len(bks)<2: continue
        gs=[]; bid=[]
        for bi,b in enumerate(bks):
            for g in by_book[b]: gs.append(T_nod(g)); bid.append(bi)
        V=torch.stack([enc(g) for g in gs]); L=smooth_ap_loss(V,torch.tensor(bid,device=DEV))
        if L is None: continue
        opt.zero_grad(); L.backward(); opt.step()
print('  encoder listo',flush=True)
with torch.no_grad(): PHI=torch.stack([enc(T_nod(g)) for g in train])
def match(nod):
    with torch.no_grad(): qv=enc(torch.as_tensor(nod,device=DEV)); sims=PHI@qv
    return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]

# ---------- paginas de test por volumen ----------
# PRIMERO filtrar rango/shard por NOMBRE de carpeta (rapido), y SOLO cargar los pkls que tocan
print('Seleccionando volumenes (rango/shard) y mapeando sus paginas de test...',flush=True)
cand=[os.path.basename(d.rstrip('/')) for d in sorted(glob.glob(f'{B}/0*/'))]
cand=[v for v in cand if v in by_book]                        # solo volumenes de train
if VOL_HASTA>0: cand=cand[VOL_DESDE:VOL_HASTA]
elif VOL_DESDE>0: cand=cand[VOL_DESDE:]
cand=[v for i,v in enumerate(cand) if i%NSHARD==SHARD]         # cada GPU coge unos (par/impar)
test_pages={}
for v in cand:
    fp=f'{B}/{v}/feats_encoder.pkl'
    if not os.path.exists(fp): continue
    try: pages=pickle.load(open(fp,'rb'))['pages']            # solo se cargan los ~75 que tocan
    except Exception: continue
    uniq=sorted(set(pages),key=pn)
    if len(uniq)<12: continue
    test_pages[v]=set(pn(p) for p in uniq[5::10])
print(f'  volumenes a procesar (rango[{VOL_DESDE}:{VOL_HASTA}] shard {SHARD}/{NSHARD}): {len(test_pages)}',flush=True)

# ---------- streaming del tar: procesar un VOLUMEN cada vez ----------
rng=random.Random(1234)
pt1=pp10=ptot=0; gt1=gp10=gtot=0; nvol=0
cur_vol=None; grp_feats=[]

def eval_volumen(v, paginas_feats, grp):
    """paginas_feats: dict pagina->[features]; grp: [features de todo el volumen]"""
    global pt1,pp10,ptot,gt1,gp10,gtot
    for pgnum,fl in paginas_feats.items():
        if len(fl)<2: continue
        nod=normalize(np.asarray(fl,np.float32)).astype(np.float32)
        t10=match(nod); ptot+=1; pt1+=int(t10[0]==v); pp10+=p10n(t10,v)
    if len(grp)>=2:
        nod=normalize(np.asarray(grp,np.float32)).astype(np.float32)
        t10=match(nod); gtot+=1; gt1+=int(t10[0]==v); gp10+=p10n(t10,v)

print(f'Procesando carpetas ({IMG_DIR})...',flush=True)
for vol in sorted(test_pages):
    vdir=f'{IMG_DIR}/{vol}'
    if not os.path.isdir(vdir): continue
    pag_feats=defaultdict(list); grp_feats=[]
    for fn in sorted(glob.glob(f'{vdir}/{vol}_*.png')):
        try: num=int(os.path.basename(fn).split('_')[-1].split('.')[0])
        except Exception: continue
        if num not in test_pages[vol]: continue
        try: img=Image.open(fn).convert('L')
        except Exception: continue
        words=palabras_de_pagina(img)
        if len(words)>MAXW: words=rng.sample(words,MAXW)
        for w in words:
            f=extract(w); pag_feats[num].append(f); grp_feats.append(f)
    eval_volumen(vol, pag_feats, grp_feats); nvol+=1
    if nvol%50==0: print(f'  {nvol} vols | pag {ptot} grupo {gtot}',flush=True)

print(f'\n===== TRAZO vs NOMBRES — palabras de DIALOGO de test =====',flush=True)
print(f'GRUPO   | Queries {gtot:5d} | Top-1 {gt1/max(gtot,1):.1%} | P@10n {gp10/max(gtot,1):.1%}',flush=True)
print(f'PAGINA  | Queries {ptot:5d} | Top-1 {pt1/max(ptot,1):.1%} | P@10n {pp10/max(ptot,1):.1%}',flush=True)
print('FIN',flush=True)