"""
exp_sin_cluster.py — ¿mejor SIN agrupar? Cada RECORTE = un nodo directo (no se clusteriza en personajes).
Compara, con el MISMO encoder/entrenamiento (AP + hard-neg + page-graphs, MAXP=30):
  A) page-graphs CON clustering (grafo_pagina) = lo de ahora (87.2/71.6)
  B) page-graphs SIN clustering = cada recorte de la pagina es un nodo (normalizado)
Tambien evalua la QUERY de test de las dos formas. Guarda exp_sin_cluster.txt.
Uso: CUDA_VISIBLE_DEVICES=5 python3 exp_sin_cluster.py
"""
import pickle, glob, os, random
import numpy as np
import torch, torch.nn as nn
from collections import Counter, defaultdict
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; THRESH=0.30; ALPHA=0.50; TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; SEED=0; MAXP=30
MAXNODES=40    # tope de recortes por grafo (sin cluster) para no explotar memoria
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
def grafo_cluster(Fp,Sp):
    """CON clustering: 1 nodo por personaje (centroide)."""
    if len(Fp)<2: return None
    D=ALPHA*cosine_distances(normalize(Fp))+(1-ALPHA)*sdm(Sp)
    lab=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',distance_threshold=THRESH).fit_predict(D)
    sz=Counter(lab); valid=[l for l in sorted(set(lab)) if sz[l]>=2]
    if not valid: return None
    return np.stack([norm1(Fp[lab==l].mean(0)) for l in valid]).astype(np.float32)
def grafo_directo(Fp,Sp):
    """SIN clustering: cada recorte = un nodo (normalizado). Tope MAXNODES."""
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

# construir page-graphs (train) con la funcion elegida
def build_pagegraphs(graf_fn):
    by=defaultdict(list)
    for g in train:
        if len(g['nod'])>=1: by[g['vol']].append(g['nod'])
    for d in sorted(glob.glob(f'{B}/0*/')):
        v=os.path.basename(d.rstrip('/'))
        if v not in by: continue
        fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
        if not (os.path.exists(fp) and os.path.exists(sp)): continue
        try: feats=pickle.load(open(fp,'rb')); strings=pickle.load(open(sp,'rb'))
        except: continue
        F=np.asarray(feats['features'],np.float32); pages=feats['pages']
        if F.ndim!=2 or len(strings)!=len(pages): continue
        uniq=sorted(set(pages),key=pn)
        if len(uniq)<12: continue
        testp=set(uniq[5::10]); trainp=[p for p in uniq if p not in testp]
        random.seed(hash(v)%(2**32)); random.shuffle(trainp); trainp=trainp[:MAXP]
        for pg in trainp:
            fl=[F[i] for i,p in enumerate(pages) if p==pg]; sl=[strings[i] for i,p in enumerate(pages) if p==pg]
            nod=graf_fn(np.asarray(fl,np.float32),sl)
            if nod is not None: by[v].append(nod)
    return by

# eval de pagina con la funcion elegida
def page_queries(graf_fn):
    out=[]
    for d in sorted(glob.glob(f'{B}/0*/')):
        v=os.path.basename(d.rstrip('/'))
        fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
        if not (os.path.exists(fp) and os.path.exists(sp)): continue
        try: feats=pickle.load(open(fp,'rb')); strings=pickle.load(open(sp,'rb'))
        except: continue
        F=np.asarray(feats['features'],np.float32); pages=feats['pages']
        if F.ndim!=2 or len(strings)!=len(pages): continue
        uniq=sorted(set(pages),key=pn)
        if len(uniq)<12: continue
        for pg in sorted(uniq[5::10],key=pn):
            fl=[F[i] for i,p in enumerate(pages) if p==pg]; sl=[strings[i] for i,p in enumerate(pages) if p==pg]
            nod=graf_fn(np.asarray(fl,np.float32),sl)
            if nod is not None: out.append((v,nod))
    return out

def entrenar_y_evaluar(graf_fn,nombre):
    by=build_pagegraphs(graf_fn)
    bkeys=[b for b in by if len(by[b])>=2]
    bv=[norm1(np.concatenate(by[b],0).mean(0)) for b in bkeys]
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
                for nod in by[b]: gs.append(T_nod(nod)); bid.append(bi)
            V=torch.stack([enc(g) for g in gs]); L=smooth_ap_loss(V,torch.tensor(bid,device=DEV))
            if L is None: continue
            opt.zero_grad(); L.backward(); opt.step()
    with torch.no_grad(): PHI=torch.stack([enc(T_nod(g['nod'])) for g in train])
    @torch.no_grad()
    def match(nod):
        qv=enc(torch.as_tensor(nod,device=DEV)); sims=PHI@qv
        return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]
    # grupo
    t1=p10=tt=0
    for g in test:
        top10=match(g['nod']); v=g['vol']; tt+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    grp=(t1/tt,p10/tt)
    # pagina (misma funcion de grafo para la query)
    t1=p10=tt=0
    for v,nod in page_queries(graf_fn):
        top10=match(nod); tt+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    pag=(t1/tt,p10/tt)
    row=f'{nombre:<28} | Book {grp[0]*100:.1f}/{grp[1]*100:.1f} | Page {pag[0]*100:.1f}/{pag[1]*100:.1f}'
    print(row,flush=True); open('exp_sin_cluster.txt','a').write(row+'\n'); return row

open('exp_sin_cluster.txt','w').write('SIN CLUSTER (cada recorte = 1 nodo). Top-1/P@10n %\n(referencia CON cluster = Book 87.2/88.2 | Page 71.6/72.6)\n\n')
print('== SIN clustering (cada recorte = 1 nodo) ==',flush=True); entrenar_y_evaluar(grafo_directo,'sin clustering (recortes)')
print('FIN',flush=True)
