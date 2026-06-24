#!/usr/bin/env python3
"""
Recalcula centroids_TAG_named.pkl desde feats.pkl + labels_TAG_named.pkl.
SOLO escribe si el nº de recortes alinea con labels (garantía de que el conjunto
de recortes coincide con el original → centroides reproducen los borrados).

Salida de proceso:
  - imprime 'ALIGN OK' y guarda si len(feats)==len(labels)
  - imprime 'MISMATCH n_feats vs n_labels' y NO guarda si no cuadra
Uso: VOL_ID=... TAG=tridis_a0.50_t0.30 python make_centroids.py
"""
import os, pickle, sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize

VOL_ID   = os.environ['VOL_ID']
TAG      = os.environ.get('TAG', 'tridis_a0.50_t0.30')
OUT_BASE = os.environ.get('OUT_BASE', '/data/113-1/users/msiles/teatro_results')
OUT_DIR  = Path(OUT_BASE) / VOL_ID

feats = pickle.load(open(OUT_DIR / 'feats.pkl', 'rb'))['features']
d = pickle.load(open(OUT_DIR / f'labels_{TAG}_named.pkl', 'rb'))
labels = np.array(d['labels']); names = {int(k): v for k, v in d['names'].items()}

if len(feats) != len(labels):
    print(f'{VOL_ID}: MISMATCH {len(feats)} feats vs {len(labels)} labels → NO guardo')
    sys.exit(2)

feats = normalize(feats)
cents = {}
for cid, nm in names.items():
    idx = [k for k in range(len(labels)) if labels[k] == cid]
    if not idx:
        continue
    c = feats[idx].mean(0); c /= (np.linalg.norm(c) + 1e-9)
    cents[cid] = {'name': nm, 'count': len(idx), 'centroid': c.astype(np.float32)}
pickle.dump(cents, open(OUT_DIR / f'centroids_{TAG}_named.pkl', 'wb'))
print(f'{VOL_ID}: ALIGN OK ({len(feats)}={len(labels)}) → {len(cents)} centroides:', [v['name'] for v in cents.values()])