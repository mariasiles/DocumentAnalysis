#!/usr/bin/env python3
"""
Dibuja sobre una página del volumen una caja de color por personaje, usando las
etiquetas YA calculadas (labels_*.pkl). NO recalcula features/transcripción/
clustering: solo re-segmenta la página (BLLA, determinista) para recuperar las
coordenadas de cada recorte —que el pipeline no guardó— y las empareja, en orden,
con la etiqueta correspondiente.

Entrada : labels_TAG.pkl  (labels + página de cada recorte + nombres)
Salida  : overlay_pPAG_TAG.png  (la página con cajas de color + nombre)

Uso:
  CUDA_VISIBLE_DEVICES=0 VOL_ID=0000099771 TAG=tridis_a0.50_t0.30 PAGE=14 \
  OUT_BASE=/data/113-1/users/msiles/teatro_results python overlay_page.py
"""
import os, sys, pickle, colorsys
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw, ImageFont

# reutiliza segmentación, boundaries y BLLA del pipeline (sin ejecutar su main)
sys.path.insert(0, '/home/msiles/project')
import test_clustering as tc

VOL_ID   = os.environ.get('VOL_ID', '0000099771')
TAG      = os.environ.get('TAG', 'tridis_a0.50_t0.30')
PAGE     = int(os.environ.get('PAGE', '14'))
OUT_BASE = os.environ.get('OUT_BASE', '/data/113-1/users/msiles/teatro_results')
OUT_DIR  = Path(OUT_BASE) / VOL_ID
ORIG_DIR = Path(f'/data/123-1/datasets/AnyScript/original/{VOL_ID}')
BINA_DIR = Path(f'/data/123-1/datasets/AnyScript/binarized/{VOL_ID}')
DEVICE   = 'cuda:0'

def boxes_for_page(page_path):
    """Re-segmenta la página igual que el pipeline → cajas en coords de página
    completa, EN EL MISMO ORDEN que se generaron los recortes."""
    im_full = Image.open(page_path).convert('L')
    pw, ph  = im_full.size
    bounds  = tc.get_boundaries(BINA_DIR / page_path.name, pw, ph)
    boxes = []
    for x_start, boundary in bounds:
        if boundary - x_start < 10:
            continue
        im_crop = im_full.crop((x_start, 0, boundary, ph))
        seg = tc.blla.segment(im_crop, device=DEVICE)
        for line in seg.lines:
            if not line.baseline:
                continue
            xs = [p[0] for p in line.baseline]
            ys = [p[1] for p in line.baseline]
            x0 = max(0, min(xs) - 8)
            x1 = min(x0 + tc.NAME_WIDTH, im_crop.width)
            y0 = max(0, min(ys) - 12)
            y1 = min(im_crop.height, max(ys) + 15)
            if x1 - x0 < 10 or y1 - y0 < 5:
                continue
            # a coords de página completa (sumar el offset del medio-folio)
            boxes.append((x_start + x0, y0, x_start + x1, y1))
    return im_full, boxes

def palette(names):
    cids = sorted(names)
    cols = {}
    for i, cid in enumerate(cids):
        r, g, b = colorsys.hsv_to_rgb(i / max(len(cids), 1), 0.70, 0.95)
        cols[cid] = (int(r*255), int(g*255), int(b*255))
    return cols

def main():
    d = pickle.load(open(OUT_DIR / f'labels_{TAG}.pkl', 'rb'))
    labels = list(d['labels']); pages = d['pages']
    names  = {int(k): v for k, v in d['names'].items()}

    page_name = f'{VOL_ID}_{PAGE}.png'
    page_path = ORIG_DIR / page_name
    if not page_path.exists():
        sys.exit(f'No existe {page_path}')

    # etiquetas de ESTA página, en orden de segmentación
    page_labels = [labels[k] for k in range(len(labels)) if pages[k] == page_name]
    im, boxes = boxes_for_page(page_path)

    print(f'Página {PAGE}: {len(boxes)} cajas segmentadas | {len(page_labels)} etiquetas')
    if len(boxes) != len(page_labels):
        print('  ⚠️ desajuste de conteo → empareja hasta el mínimo')
    n = min(len(boxes), len(page_labels))

    cols = palette(names)
    im = im.convert('RGB')
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
    except Exception:
        font = ImageFont.load_default()

    # secuencia de locutores (no ruido) en orden de lectura, con centro de su caja
    seq = []
    seen = Counter()
    for i in range(n):
        cid = int(page_labels[i])
        if cid == -1:
            continue                       # ruido → no se dibuja
        x0, y0, x1, y1 = boxes[i]
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        seq.append((cid, (x0, y0, x1, y1), (cx, cy)))
        seen[names.get(cid, '?')] += 1

    # ARISTAS: conecta cada locutor con el siguiente distinto (orden de lectura)
    import math
    for (a, _, pa), (b, _, pb) in zip(seq, seq[1:]):
        if a == b:
            continue                       # mismo personaje seguido → mismo turno
        draw.line([pa, pb], fill=(40, 40, 40), width=3)
        # punta de flecha en el destino
        ang = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        for da in (math.radians(150), math.radians(-150)):
            draw.line([pb, (pb[0] + 16 * math.cos(ang + da),
                            pb[1] + 16 * math.sin(ang + da))], fill=(40, 40, 40), width=3)

    # CAJAS + nombre (encima de las aristas)
    for cid, (x0, y0, x1, y1), _ in seq:
        c = cols.get(cid, (120, 120, 120))
        draw.rectangle([x0, y0, x1, y1], outline=c, width=4)
        draw.text((x0, max(0, y0 - 28)), names.get(cid, '?'), fill=c, font=font)

    out = OUT_DIR / f'overlay_p{PAGE}_{TAG}.png'
    im.save(out)
    print(f'  → {out}')
    print('  personajes en esta página:', dict(seen))
    # espejo a project
    mirror = Path('/home/msiles/project/test_clusters') / VOL_ID
    if mirror.resolve() != OUT_DIR.resolve():
        mirror.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(out, mirror / out.name)
        print(f'  → (espejo) {mirror / out.name}')

if __name__ == '__main__':
    main()
