"""
multiscale_train.py — BARRIDO por tamaño de grupo. Fusiona shards (grafos etiquetados con su
tamaño k=1..5), y para cada CONFIG entrena (AP+hard-neg, muestreo KPB) y evalua grupo+pagina.
Configs: s1..s5 (solo tamano k) y c12..c12345 (acumulados). Reparto en 2 GPUs via env CONFIGS.
Uso: NSHARD=6 CONFIGS=s1,s2,s3,s4,s5 OUT=ms_A.txt CUDA_VISIBLE_DEVICES=4 python3 multiscale_train.py
"""
import pickle, glob, os, random
import numpy as np
import torch, torch.nn as nn
from collections import Counter, defaultdict
from sklearn.preprocessing import normalize

_ROOT='/data/113-1/users/msiles'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; SEED=0; KPB=10
NSHARD=int(os.environ.get('NSHARD','6')); PQ_CACHE=f'{G}/_page_queries_eval.pkl'
CONFIGS=os.environ.get('CONFIGS','s1,s2,s3,s4,s5,c12,c123,c1234,c12345').split(',')
OUT=os.environ.get('OUT','multiscale_results.txt')
SIZES={'s1':{1},'s2':{2},'s3':{3},'s4':{4},'s5':{5},
       'c12':{1,2},'c123':{1,2,3},'c1234':{1,2,3,4},'c12345':{1,2,3,4,5}}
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
# fusionar shards (grafos etiquetados por tamano)
ms=defaultdict(list)
for sh in range(NSHARD):
    f=f'{G}/_ms_shard{sh}_of{NSHARD}.pkl'
    if not os.path.exists(f): print('FALTA',f,flush=True); continue
    for v,lst in pickle.load(open(f,'rb')).items(): ms[v].extend(lst)   # lst = [(k,nod),...]
print(f'  volumenes con multi-escala: {len(ms)}',flush=True)
page_q=pickle.load(open(PQ_CACHE,'rb'))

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
def Tn(nod): return torch.as_tensor(nod,device=DEV)

def run_config(name):
    sizes=SIZES[name]
    allg=defaultdict(list)
    for v,lst in base.items(): allg[v].extend(lst)                  # librito base SIEMPRE
    ng=0
    for v,lst in ms.items():
        for (k,nod) in lst:
            if k in sizes: allg[v].append(nod); ng+=1
    bkeys=[b for b in allg if len(allg[b])>=2]
    bv=[norm1(np.concatenate(allg[b],0).mean(0)) for b in bkeys]
    BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
    def hard_batch(a):
        idx=torch.topk(BV@BV[a],min(N_BOOKS,len(bkeys))).indices.cpu().numpy(); return [bkeys[i] for i in idx]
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
    return grp,pag,ng

for name in CONFIGS:
    print(f'== {name} (sizes {sorted(SIZES[name])}) ==',flush=True)
    grp,pag,ng=run_config(name)
    row=f'{name:<8} sizes={str(sorted(SIZES[name])):<15} | Book {grp[0]*100:>5.1f}/{grp[1]*100:>5.1f} | Page {pag[0]*100:>5.1f}/{pag[1]*100:>5.1f}  (ms_graphs={ng})'
    print(row,flush=True); open(OUT,'a').write(row+'\n')
print('FIN',flush=True)
