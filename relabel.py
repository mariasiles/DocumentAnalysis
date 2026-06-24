#!/usr/bin/env python3
"""
Renombrado final de clusters (paso cosmético, manual por volumen).

El clustering (Etapa 1) y el anclaje al reparto (Etapa 2) son generales y NO se
tocan. Pero TRIDIS a veces lee mal un nombre y deja un cluster correcto bajo una
etiqueta cruda (ej. «ormo»=Bruno, «d . prison»=Trifón). Este paso aplica un mapa
RENAME sobre el resultado YA calculado, fusionando los clusters que pasan a tener
el mismo nombre, y descarta (DROP) los que son ruido.

Entrada : labels_TAG.pkl
Salida  : labels_TAG_named.pkl + characters_TAG_named.json

Uso:
  VOL_ID=0000222911 TAG=tridis_a0.50_t0.30 \
  RENAME="ormo:bruno,d . prison:trifon,d . barlos:carlos" DROP="ibid" \
  OUT_BASE=/data/113-1/users/msiles/teatro_results python relabel.py
"""
import os, pickle, json
from pathlib import Path
import numpy as np

VOL_ID   = os.environ.get('VOL_ID', '0000222911')
TAG      = os.environ.get('TAG', 'tridis_a0.50_t0.30')
OUT_BASE = os.environ.get('OUT_BASE', '/data/113-1/users/msiles/teatro_results')
OUT_DIR  = Path(OUT_BASE) / VOL_ID

RENAME = {}
# separador ';' (los nombres de cluster pueden contener comas, ej. "de la una parte , a")
for pair in os.environ.get('RENAME', '').split(';'):
    if ':' in pair:
        k, v = pair.split(':', 1)
        RENAME[k.strip().lower()] = v.strip().lower()
# DROP: nombres de cluster a descartar (→ ruido), ej. DROP="ibid;cerv"
DROP = {s.strip().lower() for s in os.environ.get('DROP', '').split(';') if s.strip()}

def main():
    d = pickle.load(open(OUT_DIR / f'labels_{TAG}.pkl', 'rb'))
    labels = np.array(d['labels'])
    pages  = d['pages']
    names  = {int(k): v for k, v in d['names'].items()}

    # 1. renombrar (los que no estén en el mapa conservan su nombre); DROP → ruido
    renamed = {cid: RENAME.get(nm, nm) for cid, nm in names.items() if nm not in DROP}
    dropped = {cid for cid, nm in names.items() if nm in DROP}

    # 2. fusionar cids que ahora comparten nombre → un cid canónico por nombre
    name2canon = {}
    for cid, nm in renamed.items():
        if nm not in name2canon:
            name2canon[nm] = cid
    remap = {cid: name2canon[renamed[cid]] for cid in renamed}
    new_labels = np.array([remap[l] if l != -1 and l not in dropped else -1 for l in labels])
    new_names  = {canon: nm for nm, canon in name2canon.items()}

    # 3. resumen
    print(f'Volumen {VOL_ID} | {len(names)} clusters → {len(new_names)} personajes')
    for cid in sorted(new_names, key=lambda c: -(new_labels == c).sum()):
        n = int((new_labels == cid).sum())
        merged = sorted({names[old] for old in remap if remap[old] == cid})
        extra  = f'  ←  {merged}' if len(merged) > 1 else ''
        print(f'  P{cid:2d}  {n:3d}  «{new_names[cid]}»{extra}')

    # 4. guardar (sufijo _named, sin pisar el original)
    ntag = f'{TAG}_named'
    pickle.dump({'labels': new_labels, 'pages': pages, 'names': new_names},
                open(OUT_DIR / f'labels_{ntag}.pkl', 'wb'))
    chars = {}
    for cid in new_names:
        pgs = sorted({pages[k] for k in range(len(new_labels)) if new_labels[k] == cid})
        chars[str(cid)] = {'name': new_names[cid], 'count': int((new_labels == cid).sum()),
                           'pages': pgs}
    json.dump(chars, open(OUT_DIR / f'characters_{ntag}.json', 'w'),
              ensure_ascii=False, indent=2)
    print(f'  → labels_{ntag}.pkl  /  characters_{ntag}.json')

if __name__ == '__main__':
    main()