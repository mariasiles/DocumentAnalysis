"""
multiscale_mix.py — config MIXTA: TODAS las de 1 pagina + hasta N_EXTRA de cada tamano 2,3,4,5
por libro (para aprender algo de grupo sin diluir las sueltas). KPB alto. Compara vs s1/MAXP30.
Uso: NSHARD=6 CUDA_VISIBLE_DEVICES=4 python3 multiscale_mix.py
"""
import pickle, glob, os, random
import numpy as np
import torch, torch.nn as nn
from collections import Counter, defaultdict
from sklearn.preprocessing import normalize

_ROOT='/data/113-1/users/msiles'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; SEED=0
KPB=20; N_EXTRA=3                       # KPB=20 (menos dilucion); 3 grupos de cada tamano grande
NSHARD=int(os.environ.get('NSHARD','6')); PQ_CACHE=f'{G}/_page_queries_eval.pkl'
def norm1(v): return v/(np.linalg.norm(v)+1e-6)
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
base=defaultdict(list)
for g in train:
    if len(g['nod'])>=1: base[g['vol']].append(g['nod'])
ms=defaultdict(list)
for sh in range(NSHARD):
    f=f'{G}/_ms_shard{sh}_of{NSHARD}.pkl'
    if os.path.exists(f):
        for v,lst in pickle.load(open(f,'rb')).items(): ms[v].extend(lst)
page_q=pickle.load(open(PQ_CACHE,'rb'))

# construir allg mixto: base + todas size1 + N_EXTRA de cada tamano 2..5
random.seed(SEED)
allg=defaultdict(list); n1=nX=0
for v,lst in base.items(): allg[v].extend(lst)
for v,lst in ms.items():
    by_k=defaultdict(list)
    for (k,nod) in lst: by_k[k].append(nod)
    for nod in by_k.get(1,[]): allg[v].append(nod); n1+=1        # TODAS las de 1
    for k in (2,3,4,5):
        pool=by_k.get(k,[])
        for nod in (pool if len(pool)<=N_EXTRA else random.sample(pool,N_EXTRA)): allg[v].append(nod); nX+=1
print(f'  size-1: {n1} | extra (2-5): {nX} | KPB={KPB}',flush=True)

bkeys=[b for b in allg if len(allg[b])>=2]
bv=[norm1(np.concatenate(allg[b],0).mean(0)) for b in bkeys]
BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
def hard_batch(a):
    idx=torch.topk(BV@BV[a],min(N_BOOKS,len(bkeys))).indices.cpu().numpy(); return [bkeys[i] for i in idx]
def Tn(nod): return torch.as_tensor(nod,device=DEV)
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
print('Entrenando (mix: todas-1 + pocas grandes)...',flush=True)
torch.manual_seed(SEED); random.seed(SEED)
enc=GraphEnc(DIN,DIM).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
for ep in range(EPOCHS):
    random.shuffle(bkeys)
    for _ in range(max(1,len(bkeys)//N_BOOKS)):
        bks=hard_batch(random.randrange(len(bkeys)))
        if len(bks)<2: continue
        gs=[]; bid=[]
        for bi,b in enumerate(bks):
            gl=allg[b]; sel=gl if len(gl)<=KPB else random.sample(gl,KPB)
            for nod in sel: gs.append(Tn(nod)); bid.append(bi)
        V=torch.stack([enc(g) for g in gs]); L=smooth_ap_loss(V,torch.tensor(bid,device=DEV))
        if L is None: continue
        opt.zero_grad(); L.backward(); opt.step()
print('  encoder listo',flush=True)
with torch.no_grad(): PHI=torch.stack([enc(Tn(g['nod'])) for g in train])
@torch.no_grad()
def match(nod):
    qv=enc(torch.as_tensor(nod,device=DEV)); sims=PHI@qv
    return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]
t1=p10=tt=0
for g in test:
    top10=match(g['nod']); v=g['vol']; tt+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
grp=(t1/tt,p10/tt)
t1=p10=tt=0
for v,Q in page_q:
    top10=match(Q['nod']); tt+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
pag=(t1/tt,p10/tt)
row=f'MIX (all-1 + {N_EXTRA} each of 2-5, KPB={KPB}) | Book {grp[0]*100:.1f}/{grp[1]*100:.1f} | Page {pag[0]*100:.1f}/{pag[1]*100:.1f}'
open('multiscale_mix.txt','w').write(row+'\n'); print('\n'+row,flush=True); print('FIN',flush=True)
