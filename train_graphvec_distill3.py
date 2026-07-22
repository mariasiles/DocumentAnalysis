"""
train_graphvec_distill3.py  —  MODELO FINAL: un ENCODER que resume cada grafo en un vector unico,
entrenado DIRECTAMENTE con Smooth-AP (mismo libro arriba) + hard-negatives + grafos-pagina de train.
SIN profesor / destilacion (comprobado: el profesor lastraba; sin el sube de ~74% a ~84% en grupo).

Ingredientes:
  - ENCODER (GraphEnc): grafo (conjunto de nodos 19200-d) -> 1 vector (atencion + pooling). Retrieval = 1 matmul.
  - Smooth-AP: coloca arriba en el ranking los grafos del MISMO libro (relevancia binaria real).
  - HARD-NEGATIVES: cada batch = libros confundibles (vecinos por vector-libro), no aleatorios.
  - GRAFOS-PAGINA de TRAIN (uniq SIN 5::10): entrena tambien "por 1 pagina", como sera la query en test.
SIN FUGA: las paginas 5::10 son SOLO test; la galeria de eval sigue siendo train_graphs.
Resultado (3 semillas): GRUPO ~84% Top-1 / ~84% P@10n | PAGINA ~63% / ~64%.
Uso:  CUDA_VISIBLE_DEVICES=0 python3 train_graphvec_distill3.py     (SEED=0/1/2 para estabilidad)
"""
import pickle, glob, os, random
import numpy as np
import torch, torch.nn as nn
from collections import Counter, defaultdict
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

_ROOT = '/data/113-1/users/msiles' if os.path.isdir('/data/113-1') else '/data-hpc/113-1/users/msiles'
B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; THRESH=0.30; ALPHA=0.50
TAU=float(os.environ.get('TAU','0.01'))           # temperatura del sigmoide de Smooth-AP
N_BOOKS=int(os.environ.get('N_BOOKS','12'))       # libros (confundibles) por batch
EPOCHS=int(os.environ.get('EPOCHS','15'))
LR=float(os.environ.get('LR','1e-3'))
DIM=int(os.environ.get('DIM','512'))              # dimension del vector-grafo
MAXP=int(os.environ.get('MAXP','6'))              # max grafos-pagina de train por volumen
SEED=int(os.environ.get('SEED','0'))
RANKLOSS=os.environ.get('RANKLOSS','ap')          # 'ap' | 'ndcg' | 'both' — TODO basado en distancia NODO-A-NODO (estilo paper, SIN teacher)
GAMMA=float(os.environ.get('GAMMA','0.5'))        # umbral para binarizar la AP: positivo = similitud nodo-a-nodo >= GAMMA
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
        nod=np.asarray(g['nodos'],np.float32)
        nod=normalize(nod) if len(nod) else nod
        out.append(dict(vol=g['vol'], nod=nod.astype(np.float32)))
    return out
print('Cargando grafos...',flush=True)
train=load(f'{G}/train_graphs.pkl'); test=load(f'{G}/test_graphs.pkl')
DIN=train[0]['nod'].shape[1]
by_book=defaultdict(list)
for g in train:
    if len(g['nod'])>=1: by_book[g['vol']].append(g)

# ---------- AUMENTO: grafos-pagina de TRAIN (uniq SIN 5::10) anadidos a by_book, con CACHE ----------
CACHE_PG=f'{G}/_cache_pagegraphs_MAXP{MAXP}.pkl'
if os.path.exists(CACHE_PG):
    print(f'Cargando grafos-pagina de cache ({CACHE_PG})...',flush=True)
    add=0
    for v,lst in pickle.load(open(CACHE_PG,'rb')).items():
        if v in by_book:
            for nod in lst: by_book[v].append(dict(vol=v,nod=nod)); add+=1
    print(f'  grafos-pagina cargados: {add}',flush=True)
else:
    print(f'Construyendo grafos-pagina de TRAIN (max {MAXP}/vol, sin las 5::10)...',flush=True)
    pg_cache=defaultdict(list); add=0
    for d in sorted(glob.glob(f'{B}/0*/')):
        v=os.path.basename(d.rstrip('/'))
        if v not in by_book: continue
        fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
        if not (os.path.exists(fp) and os.path.exists(sp)): continue
        try: feats=pickle.load(open(fp,'rb')); strings=pickle.load(open(sp,'rb'))
        except Exception: continue
        F=np.asarray(feats['features'],np.float32); pages=feats['pages']
        if F.ndim!=2 or len(strings)!=len(pages): continue
        uniq=sorted(set(pages),key=pn)
        if len(uniq)<12: continue
        testp=set(uniq[5::10])                                # NO tocar: son test
        trainp=[p for p in uniq if p not in testp]
        random.seed(hash(v)%(2**32)); random.shuffle(trainp); trainp=trainp[:MAXP]
        for pg in trainp:
            fl=[F[i] for i,p in enumerate(pages) if p==pg]
            sl=[strings[i] for i,p in enumerate(pages) if p==pg]
            Q=grafo_pagina(np.asarray(fl,np.float32),sl)
            if Q is not None: by_book[v].append(dict(vol=v,nod=Q['nod'])); pg_cache[v].append(Q['nod']); add+=1
    pickle.dump(dict(pg_cache),open(CACHE_PG,'wb'))
    print(f'  grafos-pagina anadidos: {add}  (cache guardada)',flush=True)

books=[b for b,l in by_book.items() if len(l)>=2]
random.seed(SEED); random.shuffle(books)
tr_b=books                                           # todos los libros para entrenar (no hace falta held-out)
print(f'libros: {len(books)} | din={DIN} | dim={DIM}',flush=True)
def T_nod(g): return torch.as_tensor(g['nod'],device=DEV)

lib_vol=np.array([g['vol'] for g in train]); n_lib=len(train)
libs_por_vol=Counter(lib_vol)
def p10n(top10,v):
    R=libs_por_vol.get(v,0); return int((top10==v).sum())/min(10,R) if R>0 else 0.0

# ---------- HARD NEGATIVES: vecinos por vector-libro (media de nodos) ----------
print('Precalculando vecinos de libros (hard negatives)...',flush=True)
bkeys=[b for b in tr_b if len(by_book[b])>=2]
bv=[]
for b in bkeys:
    nods=np.concatenate([g['nod'] for g in by_book[b]],0); bv.append(norm1(nods.mean(0)))
BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
def hard_batch(anchor_idx):
    sims=BV@BV[anchor_idx]
    idx=torch.topk(sims,min(N_BOOKS,len(bkeys))).indices.cpu().numpy()
    return [bkeys[i] for i in idx]

# ---------- ENCODER: grafo (conjunto de nodos) -> UN vector ----------
class GraphEnc(nn.Module):
    def __init__(s,din,d):
        super().__init__()
        s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0)   # atencion por nodo + suma ponderada
        return v/(v.norm()+1e-6)                                    # L2-norm -> coseno

def smooth_ap_loss(V,pos):
    """Smooth-AP vectorizado sobre una mascara de positivos pos[q,i] (bool). G[q,i,j]=sigmoid((S[q,j]-S[q,i])/TAU)."""
    M=V.shape[0]; S=V@V.T
    G=torch.sigmoid((S.unsqueeze(1)-S.unsqueeze(2))/TAU)
    ar=torch.arange(M,device=DEV)
    keep=torch.ones(M,M,M,device=DEV); keep[:,ar,ar]=0; keep[ar,:,ar]=0   # anula j==i y j==q (mascara, no in-place)
    G=G*keep
    rank_all=1+G.sum(2)
    rank_pos=1+(G*pos.unsqueeze(1).float()).sum(2)
    ap_terms=rank_pos/rank_all
    pos_f=pos.float(); denom=pos_f.sum(1); valid=denom>0
    if valid.sum()==0: return None
    ap_q=(ap_terms*pos_f).sum(1)/(denom+1e-6)
    return 1-ap_q[valid].mean()

def batch_from(bks):
    graphs=[]; bid=[]
    for bi,b in enumerate(bks):
        for g in by_book[b]: graphs.append(T_nod(g)); bid.append(bi)
    return graphs, torch.tensor(bid,device=DEV)

@torch.no_grad()
def node_sim_matrix(graphs):
    """DISTANCIA NODO-A-NODO cruda (estilo paper, SIN teacher): R[i,j]=media_a(max_b cos(a,b)).
       Es la relevancia GRADUADA (analoga a la edit-distance del paper). Vectorizada. Diagonal=0."""
    M=len(graphs); maxN=max(g.shape[0] for g in graphs); D=graphs[0].shape[1]
    X=torch.zeros(M,maxN,D,device=DEV); mask=torch.zeros(M,maxN,dtype=torch.bool,device=DEV)
    for i,g in enumerate(graphs):
        n=g.shape[0]; X[i,:n]=g; mask[i,:n]=True
    flat=X.reshape(M*maxN,D)
    S=(flat@flat.T).view(M,maxN,M,maxN).masked_fill(~mask.view(1,1,M,maxN),-1e9)
    best=S.max(dim=3).values                              # best[i,a,j] = mejor coseno del nodo a de i contra j
    qm=mask.view(M,maxN,1).float()
    R=(best*qm).sum(1)/(qm.sum(1)+1e-6)                   # media sobre nodos query validos
    R.fill_diagonal_(0.0)
    return R

def smooth_ndcg_loss(S,R):
    """Smooth-nDCG (paper): ordena el coseno del estudiante S segun la relevancia graduada R (nodo-a-nodo)."""
    M=S.shape[0]; ar=torch.arange(M,device=DEV)
    g=R.clamp(min=0).clone(); g[ar,ar]=0
    G=torch.sigmoid((S.unsqueeze(1)-S.unsqueeze(2))/TAU)
    keep=torch.ones(M,M,M,device=DEV); keep[:,ar,ar]=0; keep[ar,:,ar]=0
    G=G*keep
    rank=1+G.sum(2)
    dcg=(g/torch.log2(1+rank)).sum(1)
    gs,_=torch.sort(g,dim=1,descending=True)
    ideal=torch.arange(1,M+1,device=DEV,dtype=gs.dtype)
    idcg=(gs/torch.log2(1+ideal)).sum(1)
    valid=g.sum(1)>1e-6
    if valid.sum()==0: return None
    return 1-(dcg/(idcg+1e-6))[valid].mean()

def eval_student(enc):
    """Retrieval: cada grafo -> su vector; query vs galeria = 1 matmul. Top-1 y P@10 normalizado."""
    with torch.no_grad(): PHI=torch.stack([enc(T_nod(g)) for g in train])
    def match(Q):
        with torch.no_grad():
            qv=enc(torch.as_tensor(Q['nod'],device=DEV)); sims=PHI@qv
        return lib_vol[torch.argsort(sims,descending=True)[:10].cpu().numpy()]
    t1=p10=tot=0
    for g in test:
        top10=match(g); v=g['vol']; tot+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    grp=(t1/tot,p10/tot)
    t1=p10=tot=0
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
            if Q is None: continue
            top10=match(Q); tot+=1; t1+=int(top10[0]==v); p10+=p10n(top10,v)
    pag=(t1/tot,p10/tot)
    return grp,pag

# ============ entrenamiento (solo ENCODER + Smooth-AP) + eval ============
print(f'\n===== ENCODER + {RANKLOSS.upper()} + HARD-NEG + GRAFOS-PAGINA (DIM={DIM}, SEED={SEED}) =====',flush=True)
torch.manual_seed(SEED)
enc=GraphEnc(DIN,DIM).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
nb_per_ep=max(1,len(bkeys)//N_BOOKS)
for ep in range(1,EPOCHS+1):
    random.shuffle(bkeys)
    for bi in range(nb_per_ep):
        bks=hard_batch(random.randrange(len(bkeys)))
        if len(bks)<2: continue
        graphs,bid=batch_from(bks)
        V=torch.stack([enc(g) for g in graphs]); S=V@V.T
        R=node_sim_matrix(graphs)                          # distancia/similitud NODO-A-NODO (diana graduada)
        M=V.shape[0]; eye=torch.eye(M,dtype=torch.bool,device=DEV)
        same=(bid.view(-1,1)==bid.view(1,-1))&~eye         # +/- REAL: mismo libro
        pos_thr=(R>=GAMMA)&~eye                             # +/- binarizado del nodo-a-nodo (solo para RANKLOSS=ap/both)
        if RANKLOSS=='ap':
            loss=smooth_ap_loss(V,pos_thr)                 # AP con nodo-a-nodo binarizado
        elif RANKLOSS=='ndcg':
            loss=smooth_ndcg_loss(S,R)                      # nDCG graduado nodo-a-nodo
        elif RANKLOSS=='both':                             # AP(nodo-a-nodo) + nDCG(nodo-a-nodo), todo estilo paper
            ap=smooth_ap_loss(V,pos_thr); nd=smooth_ndcg_loss(S,R)
            loss=None if (ap is None or nd is None) else ap+nd
        else:                                              # 'mix' = AP con +/- REAL (mismo libro) + nDCG con distancia nodo-a-nodo
            ap=smooth_ap_loss(V,same); nd=smooth_ndcg_loss(S,R)
            loss=None if (ap is None or nd is None) else ap+nd
        if loss is None: continue
        opt.zero_grad(); loss.backward(); opt.step()
grp,pag=eval_student(enc)
print(f'{"DIM":>5} | {"GRUPO Top-1":>11} {"P@10n":>6} | {"PAGINA Top-1":>12} {"P@10n":>6}',flush=True)
print(f'{DIM:>5} | {grp[0]:>10.1%} {grp[1]:>5.1%} | {pag[0]:>11.1%} {pag[1]:>5.1%}',flush=True)
print('FIN',flush=True)
