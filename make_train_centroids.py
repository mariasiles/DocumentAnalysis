#!/usr/bin/env python3
import pickle, os
import numpy as np
from collections import defaultdict
B=os.environ.get('OUT_BASE','/data/113-1/users/msiles/teatro_results')
TAG=os.environ.get('TAG','tridis_a0.50_t0.30')
V=os.environ['VOL_ID']; d=f'{B}/{V}'
feats=pickle.load(open(f'{d}/feats_encoder.pkl','rb'))
lab=pickle.load(open(f'{d}/labels_{TAG}_named.pkl','rb'))
F=np.asarray(feats['features'],dtype=np.float32); pages=feats['pages']
if len(pages)!=len(lab['labels']):
    print(f'{V}: DESALINEADO, salto'); raise SystemExit
names={int(k):v for k,v in lab['names'].items()}
uniq=sorted(set(pages), key=lambda p:int(p.split('_')[-1].split('.')[0]))
test=set(uniq[5::10])
acc=defaultdict(list)
for i,(pg,cl) in enumerate(zip(pages,lab['labels'])):
    nm=names.get(int(cl))
    if nm is None or pg in test: continue
    acc[nm].append(F[i])
cent={nm:np.mean(v,0).astype(np.float32) for nm,v in acc.items() if v}
pickle.dump(cent, open(f'{d}/centroids_train_{TAG}_named.pkl','wb'))
print(f'{V}: {len(cent)} personajes train-only OK')
