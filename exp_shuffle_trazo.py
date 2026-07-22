"""
exp_shuffle_trazo.py  —  Experimento del tutor: ¿el modelo depende del TRAZO o de la PALABRA?
Entrena el encoder KEEPER (GraphEnc + Smooth-AP + hard-neg + grafos-pagina) igual que siempre,
y luego evalua las paginas de TEST BARAJANDO cada recorte de nombre en N tiras verticales
(N = STRIPS_LIST), re-extrayendo el feature con el mismo ViTSTR (hw_expert, verificado coseno=1).

  N=0  -> sin barajar (baseline, re-extraido): debe dar ~= al resultado normal de pagina.
  N>=2 -> barajado: si el % AGUANTA -> depende del TRAZO;  si CAE -> depende de la PALABRA.
Solo se barajan las QUERIES de test; la galeria de train queda intacta.
Uso: CUDA_VISIBLE_DEVICES=0 python3 exp_shuffle_trazo.py     (STRIPS_LIST="0,2,4,6")
"""
import sys, pickle, glob, os, random
sys.path.insert(0,'/home/msiles/project/ODAOCR')
import numpy as np
import torch, torch.nn as nn
import torchvision.transforms as TT
from PIL import Image
from collections import Counter, defaultdict
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize
from constructors import prepare_model

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; THRESH=0.30; ALPHA=0.50
ALPHA=float(os.environ.get('ALPHA','1.0'))   # 1.0 = clustering SOLO visual (sin TRIDIS); 0.5 = con TRIDIS
TAU=float(os.environ.get('TAU','0.01')); N_BOOKS=int(os.environ.get('N_BOOKS','12'))
EPOCHS=int(os.environ.get('EPOCHS','15')); LR=float(os.environ.get('LR','1e-3'))
DIM=int(os.environ.get('DIM','512')); MAXP=int(os.environ.get('MAXP','6')); SEED=int(os.environ.get('SEED','0'))
STRIPS_LIST=[int(x) for x in os.environ.get('STRIPS_LIST','0,2,4,6').split(',')]
CKPT='/data/113-1/users/msiles/models/hw_expert_from_funsd.pt'
def pn(p): return int(p.split('_')[-1].split('.')[0])
def norm1(v): return v/(np.linalg.norm(v)+1e-6)
def lev(a,b):
    if a==b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1): cur.append(min(prev[j]+1,cur[j-1]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]
def sdm(s):
    n=len(s); D=np.zeros((n,n),np.float32)
    for i in range(n):
        for j in range(i+1,n):
            m=max(len(s[i]),len(s[j])); D[i,j]=D[j,i]=lev(s[i],s[j])/m if m else 0.0
    return D
def grafo_pagina(Fp,Sp):
    if len(Fp)<2: return None
    D=cosine_distances(normalize(Fp)) if ALPHA>=1.0 else ALPHA*cosine_distances(normalize(Fp))+(1-ALPHA)*sdm(Sp)  # ALPHA=1 -> SOLO visual, sin TRIDIS
    lab=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',
                                distance_threshold=THRESH).fit_predict(D)
    sz=Counter(lab); valid=[l for l in sorted(set(lab)) if sz[l]>=2]
    if not valid: return None
    nod=np.stack([norm1(Fp[lab==l].mean(0)) for l in valid]).astype(np.float32)
    return dict(nod=nod)

# ---------- ViTSTR (hw_expert) para RE-EXTRAER (preprocesado exacto verificado coseno=1) ----------
print('Cargando ViTSTR hw_expert...',flush=True)
vit = prepare_model(5344, device=DEV, load_checkpoint=True, checkpoint_name=CKPT); vit.eval()
_to_tensor = TT.Compose([TT.PILToTensor(), lambda x:(x-x.min())/max(float(x.max()-x.min()),0.01)])
_hook={}
vit.encoder.register_forward_hook(lambda m,i,o: _hook.__setitem__('f', o['features'].detach().cpu()))
@torch.no_grad()
def extract(pil):
    im=pil.convert('L'); r=min(200/im.width,50/im.height)
    w=max(1,int(im.width*r)); h=max(1,int(im.height*r))
    im=im.resize((w,h),Image.LANCZOS)
    canvas=Image.new('L',(200,50),255); canvas.paste(im,(0,0))
    canvas=canvas.resize((224,224)).convert('RGB')
    vit({'full_images':_to_tensor(canvas)[None].to(DEV)})
    return _hook['f'].squeeze(1).flatten().numpy().astype(np.float32)

def barajar_tiras(pil, n, rng):
    """corta la imagen del nombre en n tiras verticales y las baraja (mismo trazo, palabra rota)."""
    if n<2: return pil
    w,h=pil.size; xs=[round(k*w/n) for k in range(n+1)]
    tiras=[pil.crop((xs[k],0,xs[k+1],h)) for k in range(n)]
    orden=list(range(n)); rng.shuffle(orden)
    out=Image.new(pil.mode,(w,h)); x=0
    for k in orden:
        out.paste(tiras[k],(x,0)); x+=tiras[k].size[0]
    return out

# ---------- datos (idéntico al keeper) ----------
def load(path):
    gs=pickle.load(open(path,'rb')); out=[]
    for g in gs:
        nod=np.asarray(g['nodos'],np.float32); nod=normalize(nod) if len(nod) else nod
        out.append(dict(vol=g['vol'], nod=nod.astype(np.float32)))
    return out
print('Cargando grafos...',flush=True)
train=load(f'{G}/train_graphs.pkl'); test=load(f'{G}/test_graphs.pkl')
DIN=train[0]['nod'].shape[1]
by_book=defaultdict(list)
for g in train:
    if len(g['nod'])>=1: by_book[g['vol']].append(g)
CACHE_PG=f'{G}/_cache_pagegraphs_MAXP{MAXP}.pkl'
add=0
for v,lst in pickle.load(open(CACHE_PG,'rb')).items():
    if v in by_book:
        for nod in lst: by_book[v].append(dict(vol=v,nod=nod)); add+=1
print(f'  grafos-pagina cargados: {add}',flush=True)
books=[b for b,l in by_book.items() if len(l)>=2]
random.seed(SEED); random.shuffle(books); tr_b=books
def T_nod(g): return torch.as_tensor(g['nod'],device=DEV)
lib_vol=np.array([g['vol'] for g in train]); n_lib=len(train); libs_por_vol=Counter(lib_vol)
def p10n(top10,v):
    R=libs_por_vol.get(v,0); return int((top10==v).sum())/min(10,R) if R>0 else 0.0

# hard negatives
bkeys=[b for b in tr_b if len(by_book[b])>=2]; bv=[]
for b in bkeys:
    nods=np.concatenate([g['nod'] for g in by_book[b]],0); bv.append(norm1(nods.mean(0)))
BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
def hard_batch(a):
    idx=torch.topk(BV@BV[a],min(N_BOOKS,len(bkeys))).indices.cpu().numpy(); return [bkeys[i] for i in idx]

# encoder + AP
class GraphEnc(nn.Module):
    def __init__(s,din,d):
        super().__init__(); s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0); return v/(v.norm()+1e-6)
def smooth_ap_loss(V,bid):
    M=V.shape[0]; S=V@V.T; same=(bid.view(-1,1)==bid.view(1,-1)); eye=torch.eye(M,dtype=torch.bool,device=DEV)
    pos=same&~eye; Gm=torch.sigmoid((S.unsqueeze(1)-S.unsqueeze(2))/TAU); ar=torch.arange(M,device=DEV)
    keep=torch.ones(M,M,M,device=DEV); keep[:,ar,ar]=0; keep[ar,:,ar]=0; Gm=Gm*keep
    rank_all=1+Gm.sum(2); rank_pos=1+(Gm*pos.unsqueeze(1).float()).sum(2)
    pos_f=pos.float(); den=pos_f.sum(1); valid=den>0
    if valid.sum()==0: return None
    return 1-(((rank_pos/rank_all)*pos_f).sum(1)/(den+1e-6))[valid].mean()
def batch_from(bks):
    gs=[]; bid=[]
    for bi,b in enumerate(bks):
        for g in by_book[b]: gs.append(T_nod(g)); bid.append(bi)
    return gs, torch.tensor(bid,device=DEV)

# ---------- entrenar el encoder (igual que el keeper) ----------
print('Entrenando encoder (AP + hard-neg + grafos-pagina)...',flush=True)
torch.manual_seed(SEED); enc=GraphEnc(DIN,DIM).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
nb=max(1,len(bkeys)//N_BOOKS)
for ep in range(EPOCHS):
    random.shuffle(bkeys)
    for _ in range(nb):
        bks=hard_batch(random.randrange(len(bkeys)))
        if len(bks)<2: continue
        gs,bid=batch_from(bks); V=torch.stack([enc(g) for g in gs]); L=smooth_ap_loss(V,bid)
        if L is None: continue
        opt.zero_grad(); L.backward(); opt.step()
print('  encoder listo',flush=True)

# galeria de train (vectores, SIN tocar)
with torch.no_grad(): PHI=torch.stack([enc(T_nod(g)) for g in train])
def match(nod):
    with torch.no_grad():
        qv=enc(torch.as_tensor(nod,device=DEV)); sims=PHI@qv
    return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]

# ---------- eval PAGINA + GRUPO barajando cada recorte en N tiras (re-extraido, SOLO visual) ----------
def eval_barajado(N):
    """Baraja cada recorte de test en N tiras, re-extrae, y evalua a nivel PAGINA (1 grafo/pagina)
       y GRUPO (1 grafo con TODOS los recortes de test del volumen). Cada recorte se re-extrae 1 vez."""
    rng=random.Random(1234)
    pt1=pp10=ptot=0; gt1=gp10=gtot=0
    for d in sorted(glob.glob(f'{B}/0*/')):
        v=os.path.basename(d.rstrip('/'))
        fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
        if not (os.path.exists(fp) and os.path.exists(sp)): continue
        try: feats=pickle.load(open(fp,'rb')); strings=pickle.load(open(sp,'rb'))
        except Exception: continue
        imgs=feats['imgs']; pages=feats['pages']
        if len(strings)!=len(pages): continue
        uniq=sorted(set(pages),key=pn)
        if len(uniq)<12: continue
        tp=set(uniq[5::10]); byp=defaultdict(lambda:([],[])); allf=[]; alls=[]
        for i,p in enumerate(pages):
            if p in tp:
                im=imgs[i] if isinstance(imgs[i],Image.Image) else Image.fromarray(np.asarray(imgs[i]).astype('uint8'))
                f=extract(barajar_tiras(im,N,rng))               # baraja tiras + re-extrae (1 vez)
                byp[p][0].append(f); byp[p][1].append(strings[i]); allf.append(f); alls.append(strings[i])
        # PAGINA: cada recorte barajado = un NODO directo (SIN clustering, SIN centroides)
        for p,(fl,sl) in byp.items():
            if len(fl)<1: continue
            nod=normalize(np.asarray(fl,np.float32)).astype(np.float32)   # nodos = recortes (normalizados)
            top10=match(nod); ptot+=1; pt1+=int(top10[0]==v); pp10+=p10n(top10,v)
        # GRUPO: todos los recortes de test del volumen = nodos directos (SIN clustering)
        if len(allf)>=1:
            nod=normalize(np.asarray(allf,np.float32)).astype(np.float32)
            top10=match(nod); gtot+=1; gt1+=int(top10[0]==v); gp10+=p10n(top10,v)
    return (ptot,pt1/max(ptot,1),pp10/max(ptot,1)),(gtot,gt1/max(gtot,1),gp10/max(gtot,1))

print(f'\n===== TRAZO vs PALABRA — barajado en N tiras, SOLO visual (ALPHA={ALPHA}) =====',flush=True)
print(f'{"N tiras":>8} | {"GRUPO Top-1":>11} {"P@10n":>6} (Q) | {"PAGINA Top-1":>12} {"P@10n":>6} (Q)',flush=True)
for N in STRIPS_LIST:
    pag,grp=eval_barajado(N)
    etq='baseline' if N==0 else f'{N} tiras'
    print(f'{etq:>8} | {grp[1]:>10.1%} {grp[2]:>5.1%} ({grp[0]}) | {pag[1]:>11.1%} {pag[2]:>5.1%} ({pag[0]})',flush=True)
print('FIN',flush=True)