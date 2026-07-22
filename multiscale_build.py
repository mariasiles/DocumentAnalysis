"""
multiscale_build.py — construye (CPU) su SHARD de grafos multi-escala solapados (grupos 1-5,
ventana deslizante paso 1, solo paginas de train). Guarda cache parcial _ms_shard{SHARD}.pkl.
Lanzar varios en paralelo:  SHARD=0 NSHARD=6 python3 multiscale_build.py  (y 1..5)
"""
import pickle, glob, os
import numpy as np
from collections import Counter, defaultdict
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
THRESH=0.30; ALPHA=0.50; GROUPS=[1,2,3,4,5]
SHARD=int(os.environ.get('SHARD','0')); NSHARD=int(os.environ.get('NSHARD','1'))
OUT=f'{G}/_ms_shard{SHARD}_of{NSHARD}.pkl'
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

# volumenes de train (los que tienen grafo)
vols_train=set(g['vol'] for g in pickle.load(open(f'{G}/train_graphs.pkl','rb')))
dirs=[d for d in sorted(glob.glob(f'{B}/0*/')) if os.path.basename(d.rstrip('/')) in vols_train]
dirs=[d for i,d in enumerate(dirs) if i%NSHARD==SHARD]     # este shard
print(f'shard {SHARD}/{NSHARD}: {len(dirs)} volumenes',flush=True)

ms=defaultdict(list); n=0
for k_i,d in enumerate(dirs):
    v=os.path.basename(d.rstrip('/'))
    fp=f'{d}feats_encoder.pkl'; sp=f'{d}strings_tridis.pkl'
    if not (os.path.exists(fp) and os.path.exists(sp)): continue
    try: feats=pickle.load(open(fp,'rb')); strings=pickle.load(open(sp,'rb'))
    except: continue
    F=np.asarray(feats['features'],np.float32); pages=feats['pages']
    if F.ndim!=2 or len(strings)!=len(pages): continue
    uniq=sorted(set(pages),key=pn)
    if len(uniq)<12: continue
    testp=set(uniq[5::10]); trainp=[p for p in uniq if p not in testp]
    by_pg={p:([F[i] for i,pp in enumerate(pages) if pp==p],[strings[i] for i,pp in enumerate(pages) if pp==p]) for p in trainp}
    for k in GROUPS:
        for i in range(len(trainp)-k+1):
            fl=[]; sl=[]
            for p in trainp[i:i+k]: fl+=by_pg[p][0]; sl+=by_pg[p][1]
            nod=grafo_pagina(np.asarray(fl,np.float32),sl)
            if nod is not None: ms[v].append((k,nod)); n+=1   # etiqueta con el tamaño de grupo k
    if (k_i+1)%100==0: print(f'  shard{SHARD}: {k_i+1}/{len(dirs)} vols, {n} grafos',flush=True)
pickle.dump(dict(ms),open(OUT,'wb'))
print(f'FIN shard{SHARD}: {n} grafos -> {OUT}',flush=True)
