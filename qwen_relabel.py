#!/usr/bin/env python3
"""
Etiquetado de clusters con Qwen2.5-VL: mira los recortes de cada cluster y decide
el nombre real (fusionando variantes cortadas/mal leídas y marcando ruido).
Automatiza el relabel manual.

Lee labels_TAG.pkl + feats.pkl, monta una fila de recortes por cluster con un
índice, se lo pasa a Qwen con el reparto conocido, y devuelve un mapeo
cluster_actual -> nombre_real (o RUIDO), que imprime como RENAME/DROP listos.

Uso:
  CUDA_VISIBLE_DEVICES=0 VOL_ID=0000300438 \
  REPARTO="daniel,don joaquin,mariana,trinidad,pablo,castulo,luciano" python qwen_relabel.py
"""
import os, pickle, re
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

VOL_ID   = os.environ.get('VOL_ID', '0000300438')
TAG      = os.environ.get('TAG', 'tridis_a0.50_t0.30')
OUT_BASE = os.environ.get('OUT_BASE', '/data/113-1/users/msiles/teatro_results')
OUT_DIR  = Path(OUT_BASE) / VOL_ID
REPARTO  = os.environ.get('REPARTO', '')
MODEL    = os.environ.get('QWEN_MODEL',
    '/data/151-1/users/elopez/models/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/5b5eecc7efc2c3e86839993f2689bbbdf06bd8d4')
PERROW   = 4    # recortes por fila/cluster

def build_montage(imgs, labels, names):
    """Una fila por cluster: índice + hasta PERROW recortes. Devuelve (montaje, orden_cids)."""
    cids = sorted(set(int(l) for l in labels if l != -1),
                  key=lambda c: -sum(1 for l in labels if l == c))
    ch = 60                       # alto de fila
    rows = []
    order = []
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
    except Exception:
        font = ImageFont.load_default()
    LABW = 240   # ancho de la etiqueta (nombre del cluster, igual que en la rejilla del híbrido)
    for cid in cids:
        idx = [k for k in range(len(labels)) if labels[k] == cid][:PERROW]
        cells = []
        for k in idx:
            im = imgs[k].convert('RGB')
            r = ch / im.height
            cells.append(im.resize((max(1, int(im.width*r)), ch)))
        row_w = LABW + sum(c.width + 8 for c in cells)
        row = Image.new('RGB', (row_w, ch), (255, 255, 255))
        d = ImageDraw.Draw(row)
        d.text((6, ch//2 - 14), f'«{names[cid]}»', fill=(200, 0, 0), font=font)
        x = LABW
        for c in cells:
            row.paste(c, (x, 0)); x += c.width + 8
        rows.append(row); order.append(cid)
    W = max(r.width for r in rows)
    H = sum(r.height + 6 for r in rows)
    mont = Image.new('RGB', (W, H), (255, 255, 255))
    y = 0
    for r in rows:
        mont.paste(r, (0, y)); y += r.height + 6
    return mont, order

def main():
    d = pickle.load(open(OUT_DIR / f'labels_{TAG}.pkl', 'rb'))
    labels = list(d['labels']); names = {int(k): v for k, v in d['names'].items()}

    feats_path = OUT_DIR / 'feats.pkl'
    if feats_path.exists():
        # recortes disponibles → montaje propio (una fila por cluster, recortes grandes)
        imgs = pickle.load(open(feats_path, 'rb'))['imgs']
        mont, order = build_montage(imgs, labels, names)
        mont.save(OUT_DIR / 'qwen_montage.png')
    else:
        # sin feats → usar la rejilla del híbrido ya existente (no re-extrae)
        from collections import Counter as _C
        grid = OUT_DIR / f'clusters_hybrid_{TAG}_reparto.png'
        if not grid.exists():
            grid = OUT_DIR / f'clusters_hybrid_{TAG}.png'
        mont = Image.open(grid).convert('RGB')
        # orden = clusters por tamaño (mismo orden que la rejilla del híbrido)
        order = sorted(set(int(l) for l in labels if l != -1),
                       key=lambda c: -sum(1 for l in labels if l == c))
    n = len(order)

    # páginas random del volumen como CONTEXTO (locutores en el margen izquierdo)
    import glob, random
    NPAGES = int(os.environ.get('NPAGES', '6'))
    ORIG = f'/data/123-1/datasets/AnyScript/original/{VOL_ID}'
    def rs(im, m=1100):
        w, h = im.size; r = min(m/max(w, h), 1.0)
        return im.resize((max(1, int(w*r)), max(1, int(h*r))))
    pages = [p for p in glob.glob(f'{ORIG}/*.png') if int(p.split('_')[-1].split('.')[0]) >= 3]
    random.seed(0)
    page_imgs = [rs(Image.open(p).convert('RGB')) for p in random.sample(pages, min(NPAGES, len(pages)))]

    etiquetas = [names[c] for c in order]
    prompt = (
        f"Las primeras {len(page_imgs)} imágenes son PÁGINAS de una obra de teatro manuscrita: los nombres "
        "de los personajes (locutores) van en el MARGEN IZQUIERDO. Úsalas como contexto. "
        "La ÚLTIMA imagen es una rejilla de GRUPOS de recortes; cada grupo lleva una ETIQUETA entre «» "
        "(transcripción automática, a menudo mal) y varios recortes del nombre de un personaje. "
        f"Reparto conocido: {REPARTO}. "
        "Para CADA grupo, di el nombre real. REGLA CLAVE: NO INVENTES nombres. Si no lees con seguridad qué "
        "pone en los recortes, REPITE la etiqueta «» tal cual (no te inventes un nombre del reparto ni de las "
        "páginas). Junta solo variantes claramente iguales. Si encaja con el reparto, usa ese nombre; si es "
        "'ibid'/'cerv'/acotación/número/basura, pon 'ruido'. "
        "Responde SOLO una línea por grupo, formato 'etiqueta = nombre_real', en minúsculas. Etiquetas: "
        + ', '.join(f'«{e}»' for e in etiquetas)
    )
    print('Cargando Qwen2.5-VL...')
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map='cuda:0', local_files_only=True)
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    all_imgs = page_imgs + [mont]
    content = [{'type': 'image', 'image': im} for im in all_imgs]
    content.append({'type': 'text', 'text': prompt})
    messages = [{'role': 'user', 'content': content}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=all_imgs, return_tensors='pt').to('cuda:0')
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=600, do_sample=False)
    ans = proc.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    print('\n===== RESPUESTA QWEN =====')
    print(ans)

    # parsear "etiqueta = nombre"; mapear por etiqueta, y si no, por orden de línea
    name2cid = {names[c]: c for c in order}
    rename, drop = [], []
    lines = [l for l in ans.splitlines() if '=' in l]
    for pos, line in enumerate(lines):
        lab, nm = line.split('=', 1)
        lab = lab.strip().strip('«»').strip().lower()
        nm = nm.strip().lower().rstrip('.')
        cur = lab if lab in name2cid else (names[order[pos]] if pos < len(order) else None)
        if cur is None:
            continue
        if nm in ('ruido', 'noise', '-', ''):
            drop.append(cur)
        elif nm != cur:
            rename.append(f'{cur}:{nm}')
    print('\n===== RENAME/DROP listos =====')
    print('RENAME="' + ';'.join(rename) + '"')
    print('DROP="' + ';'.join(drop) + '"')

if __name__ == '__main__':
    main()