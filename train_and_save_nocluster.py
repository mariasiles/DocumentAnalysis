"""
train_and_save_nocluster.py — entrena y GUARDA el modelo SIN CLUSTER (cada recorte = 1 nodo).
Config: libritos base + 30 page-graphs SIN cluster (recortes directos), AP + hard-neg.
Resultado esperado: Book 86.8 / Page 74.8. Guarda encoder_nocluster.pt + gallery_nocluster.pkl.
Uso: CUDA_VISIBLE_DEVICES=5 python3 train_and_save_nocluster.py
"""
import pickle, glob, os, random
import numpy as np
import torch, torch.nn as nn
from collections import Counter, defaultdict
from sklearn.preprocessing import normalize

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; SEED=0; MAXP=30; MAXNODES=40
OUT_DIR=f'{_ROOT}/models'
def pn(p): return int(p.split('_')[-1].split('.')[0])
def norm1(v): return v/(np.linalg.norm(v)+1e-6)
def grafo_directo(Fp):
    if len(Fp)<2: return None
    nod=normalize(Fp).astype(np.float32)
    if len(nod)>MAXNODES:
        rng=np.random.RandomState(0); nod=nod[rng.choice(len(nod),MAXNODES,replace=False)]
    return nod
def load(path):
    gs=pickle.load(open(path,'rb')); out=[]
    for g in gs:
        nod=np.asarray(g['nodos'],np.float32); nod=normalize(nod) if len(nod) else nod
        out.append(dict(vol=g['vol'],nod=nod.astype(np.float32)))
    return out
print('Cargando grafos...',flush=True)
train=load(f'{G}/train_graphs.pkl'); test=load(f'{G}/test_graphs.pkl'); DIN=train[0]['nod'].shape[1]
lib_vol=np.array([g['vol'] for g in train]); libs_por_vol=Counter(lib_vol)
def p10n(t10,v):
    R=libs_por_vol.get(v,0); return int((t10==v).sum())/min(10,R) if R>0 else 0.0
# page-graphs SIN cluster
by=defaultdict(list)
for g in train:
    if len(g['nod'])>=1: by[g['vol']].append(g['nod'])
print('construyendo page-graphs sin cluster...',flush=True)
for d in sorted(glob.glob(f'{B}/0*/')):
    v=os.path.basename(d.rstrip('/'))
    if v not in by: continue
    fp=f'{d}feats_encoder.pkl'
    if not os.path.exists(fp): continue
    try: feats=pickle.load(open(fp,'rb'))
    except: continue
    F=np.asarray(feats['features'],np.float32); pages=feats['pages']
    if F.ndim!=2: continue
    uniq=sorted(set(pages),key=pn)
    if len(uniq)<12: continue
    testp=set(uniq[5::10]); trainp=[p for p in uniq if p not in testp]
    random.seed(hash(v)%(2**32)); random.shuffle(trainp); trainp=trainp[:MAXP]
    for pg in trainp:
        fl=np.asarray([F[i] for i,p in enumerate(pages) if p==pg],np.float32)
        nod=grafo_directo(fl)
        if nod is not None: by[v].append(nod)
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
def T(nod): return torch.as_tensor(nod,device=DEV)
bkeys=[b for b in by if len(by[b])>=2]
bv=[norm1(np.concatenate(by[b],0).mean(0)) for b in bkeys]
BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
def hard_batch(a):
    idx=torch.topk(BV@BV[a],min(N_BOOKS,len(bkeys))).indices.cpu().numpy(); return [bkeys[i] for i in idx]
print('Entrenando (sin cluster)...',flush=True)
torch.manual_seed(SEED); random.seed(SEED)
enc=GraphEnc(DIN,DIM).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
for ep in range(EPOCHS):
    random.shuffle(bkeys)
    for _ in range(max(1,len(bkeys)//N_BOOKS)):
        bks=hard_batch(random.randrange(len(bkeys)))
        if len(bks)<2: continue
        gs=[]; bid=[]
        for bi,b in enumerate(bks):
            for nod in by[b]: gs.append(T(nod)); bid.append(bi)
        V=torch.stack([enc(g) for g in gs]); L=smooth_ap_loss(V,torch.tensor(bid,device=DEV))
        if L is None: continue
        opt.zero_grad(); L.backward(); opt.step()
print('  entrenado',flush=True)
with torch.no_grad(): PHI=torch.stack([enc(T(g['nod'])) for g in train]).cpu().numpy()
torch.save({'state_dict':enc.state_dict(),'DIN':DIN,'DIM':DIM,'config':'librito+30pg_NOCLUSTER_AP_hardneg','seed':SEED},
           f'{OUT_DIR}/encoder_nocluster.pt')
pickle.dump({'PHI':PHI.astype(np.float32),'lib_vol':lib_vol}, open(f'{OUT_DIR}/gallery_nocluster.pkl','wb'))
print(f'GUARDADO -> {OUT_DIR}/encoder_nocluster.pt  y  gallery_nocluster.pkl',flush=True)
# verif grupo
PHIt=torch.tensor(PHI,device=DEV)
@torch.no_grad()
def match(nod):
    qv=enc(torch.as_tensor(nod,device=DEV)); sims=PHIt@qv
    return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]
t1=p10=tt=0
for g in test:
    top10=match(g['nod']); v=g['vol']; tt+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
print(f'VERIF Book {t1/tt*100:.1f}/{p10/tt*100:.1f}',flush=True); print('FIN',flush=True)
