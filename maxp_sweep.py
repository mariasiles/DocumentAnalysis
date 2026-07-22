"""
maxp_sweep.py — barrido de MAXP (nº de grafos-pagina por volumen) para ver si MAS page-graphs
suben del 84%. Config = ours (AP + hard-neg + page-graphs). Construye page-graphs hasta MAXP=20
una sola vez y reutiliza para 10/15/20. Evalua con la cache de page-queries. Añade a maxp_sweep.txt.
Uso: CUDA_VISIBLE_DEVICES=3 python3 maxp_sweep.py
"""
import pickle, glob, os, random
import numpy as np
import torch, torch.nn as nn
from collections import Counter, defaultdict
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; THRESH=0.30; ALPHA=0.50; TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; SEED=0
MAXP_LIST=[10,15,20]; MAXP_BUILD=20
PQ_CACHE=f'{G}/_page_queries_eval.pkl'; PG_CACHE=f'{G}/_cache_pagegraphs_MAXP{MAXP_BUILD}.pkl'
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
    D=ALPHA*cosine_distances(normalize(Fp))+(1-ALPHA)*sdm(Sp)
    lab=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',distance_threshold=THRESH).fit_predict(D)
    sz=Counter(lab); valid=[l for l in sorted(set(lab)) if sz[l]>=2]
    if not valid: return None
    return np.stack([norm1(Fp[lab==l].mean(0)) for l in valid]).astype(np.float32)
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
    if len(g['nod'])>=1: base[g['vol']].append(g)

# page-graphs hasta MAXP_BUILD (una vez, con cache)
if os.path.exists(PG_CACHE):
    print(f'page-graphs de cache MAXP{MAXP_BUILD}...',flush=True); pg_by_vol=pickle.load(open(PG_CACHE,'rb'))
else:
    print(f'construyendo page-graphs hasta MAXP={MAXP_BUILD} (lento)...',flush=True); pg_by_vol=defaultdict(list); n=0
    for d in sorted(glob.glob(f'{B}/0*/')):
        v=os.path.basename(d.rstrip('/'))
        if v not in base: continue
        fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
        if not (os.path.exists(fp) and os.path.exists(sp)): continue
        try: feats=pickle.load(open(fp,'rb')); strings=pickle.load(open(sp,'rb'))
        except: continue
        F=np.asarray(feats['features'],np.float32); pages=feats['pages']
        if F.ndim!=2 or len(strings)!=len(pages): continue
        uniq=sorted(set(pages),key=pn)
        if len(uniq)<12: continue
        testp=set(uniq[5::10]); trainp=[p for p in uniq if p not in testp]
        random.seed(hash(v)%(2**32)); random.shuffle(trainp); trainp=trainp[:MAXP_BUILD]
        for pg in trainp:
            fl=[F[i] for i,p in enumerate(pages) if p==pg]; sl=[strings[i] for i,p in enumerate(pages) if p==pg]
            nod=grafo_pagina(np.asarray(fl,np.float32),sl)
            if nod is not None: pg_by_vol[v].append(nod); n+=1
        if len(pg_by_vol)%200==0: print(f'  ...{len(pg_by_vol)} vols, {n} page-graphs',flush=True)
    pickle.dump(dict(pg_by_vol),open(PG_CACHE,'wb')); print(f'  total {n} page-graphs',flush=True)

# page-queries eval (cache)
print('page-queries...',flush=True); page_q=pickle.load(open(PQ_CACHE,'rb')); print(f'  {len(page_q)}',flush=True)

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
def T_nod(nod): return torch.as_tensor(nod,device=DEV)

def run_maxp(MAXP):
    by=defaultdict(list)
    for k,v in base.items(): by[k]=list(v)
    for v,lst in pg_by_vol.items():
        for nod in lst[:MAXP]: by[v].append(dict(vol=v,nod=nod))
    bkeys=[b for b in by if len(by[b])>=2]
    bv=[norm1(np.concatenate([g['nod'] for g in by[b]],0).mean(0)) for b in bkeys]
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
                for g in by[b]: gs.append(T_nod(g['nod'])); bid.append(bi)
            V=torch.stack([enc(g) for g in gs]); L=smooth_ap_loss(V,torch.tensor(bid,device=DEV))
            if L is None: continue
            opt.zero_grad(); L.backward(); opt.step()
    with torch.no_grad(): PHI=torch.stack([enc(T_nod(g['nod'])) for g in train])
    @torch.no_grad()
    def match(nod):
        qv=enc(torch.as_tensor(nod,device=DEV)); sims=PHI@qv
        return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]
    t1=p10=tot=0
    for g in test:
        top10=match(g['nod']); v=g['vol']; tot+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    grp=(t1/tot,p10/tot)
    t1=p10=tot=0
    for v,Q in page_q:
        top10=match(Q['nod']); tot+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    pag=(t1/tot,p10/tot)
    return grp,pag

open('maxp_sweep.txt','w').write(f'{"MAXP":<6} | {"Book Top-1":>10} {"P@10n":>7} | {"Page Top-1":>10} {"P@10n":>7}\n'+'-'*52+'\n')
open('maxp_sweep.txt','a').write(f'{"6 (base)":<6} |       84.0    85.4 |       64.2    65.3   (ya medido)\n')
for M in MAXP_LIST:
    print(f'== MAXP={M} ==',flush=True); grp,pag=run_maxp(M)
    row=f'{M:<6} | {grp[0]*100:>9.1f} {grp[1]*100:>7.1f} | {pag[0]*100:>9.1f} {pag[1]*100:>7.1f}'
    print(row,flush=True); open('maxp_sweep.txt','a').write(row+'\n')
print('FIN',flush=True)
