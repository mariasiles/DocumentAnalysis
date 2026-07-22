"""
ablation_table.py — ABLATION completa para el paper. Mismo protocolo de eval que train_encoder_ap
(grupo con test_graphs, pagina con grafos-pagina de test). Entrena varias variantes y las evalua:
  (1) Node-to-node (SIN entrenar)
  (2) Encoder + AP                 (sin hard-neg, sin page-graphs)
  (3) Encoder + AP + hard-neg      (sin page-graphs)
  (4) Encoder + AP + hard-neg + page-graphs   (ours, full)
Guarda ablation_results.txt con Top-1/P@10n de grupo y pagina de cada variante.
Uso: CUDA_VISIBLE_DEVICES=2 python3 ablation_table.py
"""
import pickle, glob, os, random
import numpy as np
import torch, torch.nn as nn
from collections import Counter, defaultdict
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; THRESH=0.30; ALPHA=0.50
TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; MAXP=6; SEED=0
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
    lab=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',
                                distance_threshold=THRESH).fit_predict(D)
    sz=Counter(lab); valid=[l for l in sorted(set(lab)) if sz[l]>=2]
    if not valid: return None
    nod=np.stack([norm1(Fp[lab==l].mean(0)) for l in valid]).astype(np.float32)
    return dict(nod=nod)

# ---------- datos ----------
def load(path):
    gs=pickle.load(open(path,'rb')); out=[]
    for g in gs:
        nod=np.asarray(g['nodos'],np.float32); nod=normalize(nod) if len(nod) else nod
        out.append(dict(vol=g['vol'],nod=nod.astype(np.float32)))
    return out
print('Cargando grafos...',flush=True)
train=load(f'{G}/train_graphs.pkl'); test=load(f'{G}/test_graphs.pkl')
DIN=train[0]['nod'].shape[1]
lib_vol=np.array([g['vol'] for g in train]); n_lib=len(train); libs_por_vol=Counter(lib_vol)
def p10n(t10,v):
    R=libs_por_vol.get(v,0); return int((t10==v).sum())/min(10,R) if R>0 else 0.0

# by_book base (solo grafos completos) y aug (con grafos-pagina)
by_base=defaultdict(list)
for g in train:
    if len(g['nod'])>=1: by_base[g['vol']].append(g)
by_aug=defaultdict(list)
for k,v in by_base.items(): by_aug[k]=list(v)
for v,lst in pickle.load(open(f'{G}/_cache_pagegraphs_MAXP{MAXP}.pkl','rb')).items():
    if v in by_aug:
        for nod in lst: by_aug[v].append(dict(vol=v,nod=nod))

def T_nod(g): return torch.as_tensor(g['nod'],device=DEV)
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

# ---------- eval generico (recibe funcion match) ----------
_page_cache=None
def get_page_queries():
    global _page_cache
    if _page_cache is not None: return _page_cache
    out=[]
    for d in sorted(glob.glob(f'{B}/0*/')):
        v=os.path.basename(d.rstrip('/'))
        fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
        if not (os.path.exists(fp) and os.path.exists(sp)): continue
        try: feats=pickle.load(open(fp,'rb')); strings=pickle.load(open(sp,'rb'))
        except Exception: continue
        F=np.asarray(feats['features'],np.float32); pages=feats['pages']
        if F.ndim!=2 or len(strings)!=len(pages): continue
        uniq=sorted(set(pages),key=pn)
        if len(uniq)<12: continue
        tp=set(uniq[5::10]); byp=defaultdict(lambda:([],[]))
        for i,p in enumerate(pages):
            if p in tp: fl,sl=byp[p]; fl.append(F[i]); sl.append(strings[i])
        for p,(fl,sl) in byp.items():
            Q=grafo_pagina(np.asarray(fl,np.float32),sl)
            if Q is not None: out.append((v,Q))
    _page_cache=out; print(f'  page queries: {len(out)}',flush=True); return out

def evaluate(match):
    t1=p10=tot=0
    for g in test:
        top10=match(g); v=g['vol']; tot+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    grp=(t1/tot,p10/tot)
    t1=p10=tot=0
    for v,Q in get_page_queries():
        top10=match(Q); tot+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    pag=(t1/tot,p10/tot)
    return grp,pag

# ---------- (1) Node-to-node SIN entrenar ----------
gal=[]; gid=[]
for li,g in enumerate(train):
    for nd in g['nod']: gal.append(nd); gid.append(li)
GN=torch.tensor(np.stack(gal),device=DEV); libid=torch.tensor(gid,device=DEV)
@torch.no_grad()
def match_n2n(Q):
    Qn=torch.as_tensor(Q['nod'],device=DEV); sims=Qn@GN.T
    best=torch.full((Qn.shape[0],n_lib),-1.0,device=DEV)
    best.scatter_reduce_(1,libid.unsqueeze(0).expand(Qn.shape[0],-1),sims,'amax')
    sn=best.mean(0); return lib_vol[torch.argsort(sn,descending=True)[:10].cpu().numpy()]

# ---------- entrenar encoder (parametrizado) ----------
def train_encoder(by_book, use_hardneg):
    bkeys=[b for b in by_book if len(by_book[b])>=2]
    bv=[norm1(np.concatenate([g['nod'] for g in by_book[b]],0).mean(0)) for b in bkeys]
    BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
    def hard_batch(a):
        idx=torch.topk(BV@BV[a],min(N_BOOKS,len(bkeys))).indices.cpu().numpy(); return [bkeys[i] for i in idx]
    def rand_batch():
        return random.sample(bkeys,min(N_BOOKS,len(bkeys)))
    torch.manual_seed(SEED); random.seed(SEED)
    enc=GraphEnc(DIN,DIM).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
    for ep in range(EPOCHS):
        random.shuffle(bkeys)
        for _ in range(max(1,len(bkeys)//N_BOOKS)):
            bks=hard_batch(random.randrange(len(bkeys))) if use_hardneg else rand_batch()
            if len(bks)<2: continue
            gs=[]; bid=[]
            for bi,b in enumerate(bks):
                for g in by_book[b]: gs.append(T_nod(g)); bid.append(bi)
            V=torch.stack([enc(g) for g in gs]); L=smooth_ap_loss(V,torch.tensor(bid,device=DEV))
            if L is None: continue
            opt.zero_grad(); L.backward(); opt.step()
    with torch.no_grad(): PHI=torch.stack([enc(T_nod(g)) for g in train])
    @torch.no_grad()
    def match(Q):
        qv=enc(torch.as_tensor(Q['nod'],device=DEV)); sims=PHI@qv
        return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]
    return match

# ---------- correr todas las variantes (imprime y GUARDA cada una al vuelo) ----------
HEAD=(f'{"Variant":<26} | {"Book Top-1":>10} {"P@10n":>7} | {"Page Top-1":>10} {"P@10n":>7}')
open('ablation_results.txt','w').write('ABLATION — Top-1 / P@10n (%)\n\n'+HEAD+'\n'+'-'*72+'\n')
print(HEAD,flush=True)
def run(name, match):
    grp,pag=evaluate(match)
    row=f'{name:<26} | {grp[0]*100:>9.1f} {grp[1]*100:>7.1f} | {pag[0]*100:>9.1f} {pag[1]*100:>7.1f}'
    print(row,flush=True)
    open('ablation_results.txt','a').write(row+'\n')   # guardado incremental

print('== (1) Node-to-node (sin entrenar) ==',flush=True);            run('Node-to-node (no training)', match_n2n)
print('== (2) Encoder + AP ==',flush=True);                           run('Encoder + AP', train_encoder(by_base,False))
print('== (3) AP + hard-neg ==',flush=True);                          run('AP + hard-neg', train_encoder(by_base,True))
print('== (4) AP + page-graphs (sin hard-neg) ==',flush=True);        run('AP + page-graphs', train_encoder(by_aug,False))
print('== (5) AP + hard-neg + page-graphs (ours) ==',flush=True);     run('AP + hard-neg + page-graphs (ours)', train_encoder(by_aug,True))
print('FIN',flush=True)
