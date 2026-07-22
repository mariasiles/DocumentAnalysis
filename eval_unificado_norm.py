"""
COPIA EXACTA de eval_unificado.py con UN SOLO cambio: el P@10 se normaliza por el techo
del volumen -> P@10 = (positivos en top10) / min(10, #libritos del volumen), en vez de /10.
Asi se basa sobre el 100% real y no penaliza a volumenes con pocos positivos (p.ej. 2).
Todo lo demas (score nodo-a-nodo, aristas, entrenamiento, niveles) es identico. NO toca el original.
    NIVEL=pagina|grupo   ARISTAS=0|1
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
DEV='cuda:0'; ITERS=2000; MARGIN=0.15; THRESH=0.30; ALPHA=0.50; TOPK=50
NIVEL_ENV=os.environ.get('NIVEL'); ARISTAS_ENV=os.environ.get('ARISTAS')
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

# ---------- datos ----------
def load(path):
    gs=pickle.load(open(path,'rb')); out=[]
    for g in gs:
        nod=np.asarray(g['nodos'],np.float32); ei=[]; ej=[]
        for i,j,w in g['aristas']:
            if i<len(nod) and j<len(nod) and i!=j: ei.append(i); ej.append(j)
        out.append(dict(vol=g['vol'], nod=nod, ei=np.array(ei,np.int64), ej=np.array(ej,np.int64)))
    return out
print('Cargando grafos...',flush=True)
train=load(f'{G}/train_graphs.pkl'); test=load(f'{G}/test_graphs.pkl')
by_book=defaultdict(list)
for g in train:
    if len(g['nod'])>=1: by_book[g['vol']].append(g)
books=[b for b,l in by_book.items() if len(l)>=2]
random.seed(0); random.shuffle(books)
nval=max(30,len(books)//10); val_b=set(books[:nval]); tr_b=[b for b in books if b not in val_b]
print(f'libros: {len(books)} | train {len(tr_b)} | val {len(val_b)}',flush=True)

# ---------- modelo: nodos (T + MLP) + aristas (T_aristas + beta) ----------
class Agg(nn.Module):
    def __init__(s):
        super().__init__()
        s.logT =nn.Parameter(torch.tensor(0.0)); s.g=nn.Sequential(nn.Linear(1,8),nn.ReLU(),nn.Linear(8,1))
        s.logTa=nn.Parameter(torch.tensor(0.0)); s.logB=nn.Parameter(torch.tensor(-4.0))
    def score_nodos(s,An,Bn):
        best=(An@Bn.T).max(1).values
        w=torch.softmax(best/torch.exp(s.logT),0)*torch.sigmoid(s.g(best[:,None]))[:,0]
        return (w/(w.sum()+1e-6)*best).sum()
    def score_aristas(s,An,aei,aej,Bn,bei,bej):
        if len(aei)==0 or len(bei)==0: return torch.zeros((),device=DEV)
        Qi=An[aei]; Qj=An[aej]; Mi=Bn[bei]; Mj=Bn[bej]
        S=torch.maximum(Qi@Mi.T+Qj@Mj.T, Qi@Mj.T+Qj@Mi.T)*0.5
        best=S.max(1).values
        w=torch.softmax(best/torch.exp(s.logTa),0)
        return (w*best).sum()
    def score(s,A,Bg,use_ar):
        An=torch.as_tensor(A['nod'],device=DEV); Bn=torch.as_tensor(Bg['nod'],device=DEV)
        sn=s.score_nodos(An,Bn)
        if not use_ar: return sn
        return sn + torch.exp(s.logB)*s.score_aristas(An,A['ei'],A['ej'],Bn,Bg['ei'],Bg['ej'])
agg=Agg().to(DEV); opt=torch.optim.Adam(agg.parameters(),lr=5e-3)

@torch.no_grad()
def validate():
    hit=tot=0; vb=list(val_b)
    for b in vb:
        if len(by_book[b])<2: continue
        q=by_book[b][0]; bb=None; bs=-9
        for b2 in vb:
            for li,g2 in enumerate(by_book[b2]):
                if b2==b and li==0: continue
                sc=agg.score(q,g2,False).item()
                if sc>bs: bs=sc; bb=b2
        hit+=int(bb==b); tot+=1
    return hit/max(tot,1)

print('Entrenando (SOLO nodos, held-out)...',flush=True)
best=0; best_state=None
for it in range(1,ITERS+1):
    bx=random.choice(tr_b); by=random.choice([b for b in tr_b if b!=bx])
    a,p=random.sample(by_book[bx],2); n=random.choice(by_book[by])
    loss=torch.relu(MARGIN + (1-agg.score(a,p,False)) - (1-agg.score(a,n,False)))
    opt.zero_grad(); loss.backward(); opt.step()
    if it%400==0:
        v=validate()
        if v>best: best=v; best_state={k:x.clone() for k,x in agg.state_dict().items()}
if best_state: agg.load_state_dict(best_state)
print(f'  T={torch.exp(agg.logT).item():.3f} T_aristas={torch.exp(agg.logTa).item():.3f} beta={torch.exp(agg.logB).item():.4f}',flush=True)

# ---------- galeria train (nodos) ----------
gal=[]; gid=[]
for li,g in enumerate(train):
    for nd in g['nod']: gal.append(nd); gid.append(li)
GN=torch.tensor(np.stack(gal),device=DEV); libid=torch.tensor(gid,device=DEV)
lib_vol=np.array([g['vol'] for g in train]); n_lib=len(train)
libs_por_vol=Counter(lib_vol)                        # <-- NUEVO: positivos por volumen (techo del P@10)
Tv=torch.exp(agg.logT).detach(); Bv=torch.exp(agg.logB).detach()

def p10_norm(top10,v):                               # <-- NUEVO: P@10 normalizado por el techo
    R=libs_por_vol.get(v,0)
    return int((top10==v).sum())/min(10,R) if R>0 else 0.0

@torch.no_grad()
def match(Q, use_ar, learned=True):
    """Q=dict(nod,ei,ej) -> top10 volumenes. learned: agregador vs media simple. use_ar: re-rank aristas."""
    Qn=torch.as_tensor(Q['nod'],device=DEV); sims=Qn@GN.T
    best=torch.full((Qn.shape[0],n_lib),-1.0,device=DEV)
    best.scatter_reduce_(1,libid.unsqueeze(0).expand(Qn.shape[0],-1),sims,'amax')
    if not learned:
        sn=best.mean(0)                                  # MEDIA simple (baseline, sin agregador ni aristas)
        return lib_vol[torch.argsort(sn,descending=True)[:10].cpu().numpy()]
    w=torch.softmax(best/Tv,0)*torch.sigmoid(agg.g(best.unsqueeze(-1))[...,0])
    w=w/(w.sum(0,keepdim=True)+1e-6); sn=(w*best).sum(0)
    if not use_ar:
        return lib_vol[torch.argsort(sn,descending=True)[:10].cpu().numpy()]
    cand=torch.argsort(sn,descending=True)[:TOPK].cpu().numpy(); fin=[]
    for li in cand:
        sa=agg.score_aristas(Qn,Q['ei'],Q['ej'],torch.as_tensor(train[li]['nod'],device=DEV),
                             train[li]['ei'],train[li]['ej']).item()
        fin.append((sn[li].item()+Bv.item()*sa, li))
    fin.sort(reverse=True); return lib_vol[np.array([li for _,li in fin[:10]])]

# ---------- construccion del grafo de una PAGINA (nodos>=2 + aristas de secuencia) ----------
def grafo_pagina(Fp,Sp):
    if len(Fp)<2: return None
    D=ALPHA*cosine_distances(normalize(Fp))+(1-ALPHA)*sdm(Sp)
    lab=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',
                                distance_threshold=THRESH).fit_predict(D)
    sz=Counter(lab); valid=[l for l in sorted(set(lab)) if sz[l]>=2]
    if not valid: return None
    cid={l:k for k,l in enumerate(valid)}
    nod=np.stack([norm1(Fp[lab==l].mean(0)) for l in valid]).astype(np.float32)
    seq=[cid[l] for l in lab if l in cid]; col=[]
    for c in seq:
        if not col or col[-1]!=c: col.append(c)
    ei=[]; ej=[]
    for a,b in zip(col,col[1:]):
        if a!=b: ei.append(a); ej.append(b)
    return dict(nod=nod, ei=np.array(ei,np.int64), ej=np.array(ej,np.int64))

# ---------- evaluaciones (P@10 -> normalizado) ----------
@torch.no_grad()
def eval_grupo(use_ar,learned):
    t1=pk=tot=0
    for g in test:
        top10=match(g,use_ar,learned); v=g['vol']
        tot+=1; t1+=int(top10[0]==v); pk+=p10_norm(top10,v)
    return tot,t1/tot,pk/tot

@torch.no_grad()
def eval_pagina(use_ar,learned):
    t1=pk=tot=0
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
            top10=match(Q,use_ar,learned); tot+=1
            t1+=int(top10[0]==v); pk+=p10_norm(top10,v)
    return tot,t1/tot,pk/tot

@torch.no_grad()
def eval_crudo(learned):
    t1=pk=tot=0
    for d in sorted(glob.glob(f'{B}/0*/')):
        v=os.path.basename(d.rstrip('/'))
        fp=f'{d}feats_encoder.pkl'
        if not os.path.exists(fp): continue
        try: feats=pickle.load(open(fp,'rb'))
        except Exception: continue
        F=np.asarray(feats['features'],np.float32); pages=feats['pages']
        if F.ndim!=2: continue
        uniq=sorted(set(pages),key=pn)
        if len(uniq)<12: continue
        tp=set(uniq[5::10])
        crops=[norm1(F[i]) for i,p in enumerate(pages) if p in tp]
        if not crops: continue
        top10=match(dict(nod=np.stack(crops),ei=np.array([],np.int64),ej=np.array([],np.int64)),False,learned)
        tot+=1; t1+=int(top10[0]==v); pk+=p10_norm(top10,v)
    return tot,t1/tot,pk/tot

def run(nivel,use_ar,learned):
    if nivel=='crudo': tot,t1,pk=eval_crudo(learned)
    elif nivel=='pagina': tot,t1,pk=eval_pagina(use_ar,learned)
    else: tot,t1,pk=eval_grupo(use_ar,learned)
    cfg = 'media       ' if not learned else ('NODOS+ARISTAS' if use_ar else 'aprendido    ')
    print(f'{nivel.upper():7s} | {cfg} | Queries {tot:5d} | Top-1 {t1:.1%} | P@10norm {pk:.1%}',flush=True)

print('\n===== EVAL NORMALIZADO (solo nodos, nodo-a-nodo aprendido, P@10 normalizado por techo) =====',flush=True)
run('grupo',False,True)      # GRUPO,  solo nodos (sin aristas), agregador aprendido
run('pagina',False,True)     # PAGINA, solo nodos (sin aristas), agregador aprendido
print('FIN',flush=True)
