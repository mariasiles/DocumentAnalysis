#!/usr/bin/env python3
"""
Clustering HÍBRIDO de nombres de personajes + anclaje al reparto.

Cada recorte de nombre tiene DOS representaciones:
  - visual : features del encoder ODAOCR (19200-dim, de feats.pkl) → robusto si la OCR falla
  - string : transcripción TRIDIS (HTR histórico)               → transferible entre libros

Etapa 1 — clustering híbrido:
  D(i,j) = ALPHA * coseno_visual(i,j) + (1-ALPHA) * levenshtein_norm(str_i, str_j)
  AgglomerativeClustering(metric='precomputed') → clusters; singletons → ruido.

Etapa 2 — anclaje al reparto:
  cada cluster se asigna al nombre del reparto más cercano (media de Levenshtein
  de todas sus transcripciones). Si no encaja → ruido. Clusters con el mismo
  nombre → un personaje canónico. Salida: characters_*.json (personaje → páginas).

Reutiliza la caché visual ya existente (feats.pkl) para no re-segmentar.
"""
import sys
sys.path.insert(0, '/home/msiles/project/ODAOCR')

import pickle, os, io, base64
import numpy as np
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize
import torch

torch.backends.cudnn.enabled = False

# ── Config ────────────────────────────────────────────────────────────────────
VOL_ID     = os.environ.get('VOL_ID', '0000099771')
DEVICE     = 'cuda:0'
OUT_BASE   = os.environ.get('OUT_BASE', '/home/msiles/project/test_clusters')
OUT_DIR    = Path(OUT_BASE) / VOL_ID

THRESH  = float(os.environ.get('THRESH', '0.30'))  # umbral sobre la distancia combinada
ALPHA   = float(os.environ.get('ALPHA', '0.50'))   # peso del visual (1-ALPHA = peso del string)
STR_SRC = os.environ.get('STR_SRC', 'tridis')      # 'tridis' (defecto) | 'qwen' (puerto 7000)
QWEN_PORT  = int(os.environ.get('QWEN_PORT', '7000'))
QWEN_MODEL = os.environ.get('QWEN_MODEL', 'Qwen/Qwen2-VL-7B-Instruct')

# ── Etapa 2: anclaje al reparto (personajes canónicos) ───────────────────────────
MERGE      = os.environ.get('MERGE', '1') == '1'   # 1 = anclar clusters al reparto
REPARTO    = [s.strip().lower() for s in os.environ.get('REPARTO',
              'marcia,fenisa,belisa,laura,felis,liseo,gerardo,leon,fabio').split(',') if s.strip()]
ANCHOR_THR = float(os.environ.get('ANCHOR_THR', '0.45'))  # umbral media para encajar en reparto
MIN_NEW    = int(os.environ.get('MIN_NEW', '10'))  # nº mínimo de recortes para rescatar nombre nuevo

# ── Distancia de edición normalizada ───────────────────────────────────────────
def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]

def string_distance_matrix(strings):
    n = len(strings)
    D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        si = strings[i]
        for j in range(i + 1, n):
            sj = strings[j]
            m = max(len(si), len(sj))
            d = levenshtein(si, sj) / m if m else 0.0
            D[i, j] = D[j, i] = d
    return D

# ── Transcripción con TRIDIS (HTR histórico, VisionEncoderDecoder) ──────────────
def transcribe_all_tridis(imgs):
    from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
    model = VisionEncoderDecoderModel.from_pretrained(
        'magistermilitum/tridis_HTR', local_files_only=True).to(DEVICE).eval()
    extractor = ViTImageProcessor.from_pretrained(
        'magistermilitum/tridis_HTR', local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        'magistermilitum/tridis_HTR', local_files_only=True)
    strings = []
    with torch.no_grad():
        for i, img in enumerate(imgs):
            try:
                pv = extractor(images=img.convert('RGB'), return_tensors='pt').pixel_values.to(DEVICE)
                ids = model.generate(pv, max_new_tokens=24)
                s = tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip().lower()
                s = s.strip(' .,:;-"\'')
            except Exception as e:
                s = ''
            strings.append(s)
            if (i + 1) % 50 == 0:
                print(f'  transcritas {i+1}/{len(imgs)}')
    return strings

# ── Transcripción con Qwen2-VL (servidor vLLM en puerto 7000) ───────────────────
QWEN_PROMPT = (
    "Esta es una imagen recortada del margen de un manuscrito teatral antiguo. "
    "Contiene la abreviatura del nombre de un personaje al inicio de una línea. "
    "Transcribe SOLO ese nombre o abreviatura, sin puntuación ni texto adicional. "
    "Si no hay ningún nombre legible, responde exactamente: NONE"
)

def transcribe_all_qwen(imgs):
    from openai import OpenAI
    client = OpenAI(base_url=f'http://localhost:{QWEN_PORT}/v1', api_key='dummy')
    strings = []
    for i, img in enumerate(imgs):
        try:
            buf = io.BytesIO()
            img.convert('RGB').save(buf, format='PNG')
            b64 = base64.b64encode(buf.getvalue()).decode()
            resp = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{'role': 'user', 'content': [
                    {'type': 'text', 'text': QWEN_PROMPT},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}},
                ]}],
                max_tokens=16, temperature=0.0,
            )
            s = (resp.choices[0].message.content or '').strip().lower()
            if s in ('none', 'none.', ''):
                s = ''
            # limpiar puntuación de borde
            s = s.strip(' .,:;-"\'')
        except Exception as e:
            s = ''
        strings.append(s)
        if (i + 1) % 50 == 0:
            print(f'  transcritas {i+1}/{len(imgs)}')
    return strings

# ── Etapa 2: anclar cada cluster a un nombre del reparto ────────────────────────
def name_match(word, r):
    """Distancia normalizada palabra→nombre del reparto, con bonus de abreviatura."""
    word = word.strip()
    if not word:
        return 1.0
    d = levenshtein(word, r) / max(len(word), len(r), 1)
    if len(word) >= 2 and (r.startswith(word) or word.startswith(r)):
        d = min(d, 0.4 * levenshtein(word, r) / max(len(word), len(r)))
    return d

def looks_like_name(word):
    """¿Parece un nombre de personaje (no número, no símbolo, no romano)?"""
    w = word.strip()
    if len(w) < 3:
        return False
    letters = sum(c.isalpha() for c in w)
    if letters < 3 or letters / len(w) < 0.6:
        return False
    if set(w) <= set('ivxlcdm. '):   # número romano puro
        return False
    return True

def assign_to_reparto(labels, strings):
    """Asigna cada cluster al nombre del reparto más cercano (media del cluster).
    Si no encaja con ninguno pero es grande y consistente → personaje nuevo.
    El resto → ruido. Devuelve (new_labels, info)."""
    cids = sorted(set(labels) - {-1})
    cluster_name = {}                       # cid → nombre canónico (o None=ruido)
    cluster_variants = {}
    for cid in cids:
        idx   = [k for k in range(len(labels)) if labels[k] == cid]
        crops = [strings[k] for k in idx]
        scores = {r: float(np.mean([name_match(c, r) for c in crops])) for r in REPARTO}
        best   = min(scores, key=scores.get)
        maj    = Counter([c for c in crops if c]).most_common(1)[0][0] if any(crops) else ''
        if scores[best] <= ANCHOR_THR:
            cluster_name[cid] = best                          # encaja en reparto
        elif len(idx) >= MIN_NEW and looks_like_name(maj):
            cluster_name[cid] = maj                           # personaje nuevo (ej. lucia)
        else:
            cluster_name[cid] = None                          # ruido
        cluster_variants[cid] = maj

    # nombre canónico → char_id
    name2char = {}
    for cid in cids:
        nm = cluster_name[cid]
        if nm is not None and nm not in name2char:
            name2char[nm] = len(name2char)

    new_labels = np.array([name2char[cluster_name[l]]
                           if l != -1 and cluster_name[l] is not None else -1
                           for l in labels])
    info = {}
    for nm, ch in name2char.items():
        variants = sorted({cluster_variants[cid] for cid in cids if cluster_name[cid] == nm})
        info[ch] = {'name': nm, 'in_reparto': nm in REPARTO, 'variants': variants}
    return new_labels, info

# ── Visualización (etiqueta = string mayoritario del cluster) ───────────────────
def save_grid(imgs, labels, strings, path, names=None, cell_h=65, cell_w=280, cols=6):
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
    except Exception:
        font = ImageFont.load_default()

    def fit(im):
        im = im.convert('RGB')
        r  = min(cell_w / im.width, cell_h / im.height)
        w  = max(1, int(im.width * r)); h = max(1, int(im.height * r))
        im = im.resize((w, h), Image.LANCZOS)
        cell = Image.new('RGB', (cell_w, cell_h), (255, 255, 255))
        cell.paste(im, (0, 0))
        return cell

    rows = []
    for cid in sorted(set(labels)):
        idx = [k for k, l in enumerate(labels) if l == cid]
        group_strs = [strings[k] for k in idx if strings[k]]
        majority = Counter(group_strs).most_common(1)[0][0] if group_strs else '?'
        if cid >= 0:
            ref = (names or {}).get(cid)
            if ref and ref != majority:
                label = f'P{cid}  «{ref}»  (TRIDIS: {majority})  —  {len(idx)} recortes'
            else:
                label = f'P{cid}  «{majority}»  —  {len(idx)} recortes'
            color = (0, 110, 0)
        else:
            label = f'RUIDO  —  {len(idx)}'
            color = (180, 0, 0)
        hdr = Image.new('RGB', (cell_w * cols, 20), (230, 230, 230))
        ImageDraw.Draw(hdr).text((4, 2), label, fill=color, font=font)
        rows.append(hdr)
        cells = [fit(imgs[k]) for k in idx]
        for i in range(0, len(cells), cols):
            row = Image.new('RGB', (cell_w * cols, cell_h), (250, 250, 250))
            for j, c in enumerate(cells[i:i+cols]):
                row.paste(c, (j * cell_w, 0))
            rows.append(row)

    if not rows:
        return
    W = max(r.width for r in rows)
    canvas = Image.new('RGB', (W, sum(r.height for r in rows) + len(rows)), (250, 250, 250))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y)); y += r.height + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print(f'  → {path}')

# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Volumen: {VOL_ID} | ALPHA(visual)={ALPHA} | THRESH={THRESH}')

    # 1. Cargar caché visual existente (imgs + features ODAOCR encoder)
    vis_cache = OUT_DIR / 'feats.pkl'
    if not vis_cache.exists():
        raise SystemExit(f'No existe {vis_cache}. Corre primero test_clustering.py (encoder).')
    d = pickle.load(open(vis_cache, 'rb'))
    imgs, features = d['imgs'], d['features']
    page_ids = d.get('pages', [''] * len(imgs))
    print(f'{len(imgs)} recortes | visual {features.shape}')

    # 2. Transcripciones (cacheadas aparte según fuente)
    str_cache = OUT_DIR / f'strings_{STR_SRC}.pkl'
    if str_cache.exists():
        print(f'Cargando transcripciones ({STR_SRC}) de caché...')
        strings = pickle.load(open(str_cache, 'rb'))
    else:
        print(f'Transcribiendo recortes con {STR_SRC.upper()}...')
        if STR_SRC == 'qwen':
            strings = transcribe_all_qwen(imgs)
        else:
            strings = transcribe_all_tridis(imgs)
        pickle.dump(strings, open(str_cache, 'wb'))
        print('Transcripciones guardadas.')

    # 3. Matriz de distancia combinada
    print('Construyendo matriz de distancia combinada...')
    Dv = cosine_distances(normalize(features))         # [0..~1]
    Ds = string_distance_matrix(strings)               # [0..1]
    D  = ALPHA * Dv + (1 - ALPHA) * Ds

    # 4. Clustering sobre matriz precomputada
    agg = AgglomerativeClustering(
        n_clusters=None, metric='precomputed',
        linkage='average', distance_threshold=THRESH)
    labels = agg.fit_predict(D)

    # singletons → ruido
    sizes  = Counter(labels)
    labels = np.array([l if sizes[l] >= 2 else -1 for l in labels])
    n_cl   = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())
    print(f'\nEtapa 1 (clustering): {n_cl} clusters | Ruido: {n_noise}/{len(labels)}')

    tag = f'{STR_SRC}_a{ALPHA:.2f}_t{THRESH:.2f}'

    # 5. Etapa 2: anclaje al reparto
    if MERGE:
        labels, info = assign_to_reparto(labels, strings)
        n_char = len(info)
        n_noise2 = int((labels == -1).sum())
        print(f'Etapa 2 (anclaje reparto, THR={ANCHOR_THR}): {n_cl} clusters → {n_char} personajes | Ruido: {n_noise2}/{len(labels)}')
        for cid, d_ in sorted(info.items(), key=lambda kv: -(labels == kv[0]).sum()):
            n = int((labels == cid).sum())
            tagr = '' if d_['in_reparto'] else '  [NUEVO]'
            print(f'  P{cid:2d}  {n:3d}  «{d_["name"]}»{tagr}  ←  {d_["variants"]}')
        # JSON personaje → páginas (para co-ocurrencia)
        chars = {}
        for cid, d_ in info.items():
            pgs = sorted({page_ids[k] for k in range(len(labels)) if labels[k] == cid})
            chars[str(cid)] = {'name': d_['name'], 'in_reparto': d_['in_reparto'],
                               'count': int((labels == cid).sum()),
                               'variants': d_['variants'], 'pages': pgs}
        import json
        jpath = OUT_DIR / f'characters_{tag}.json'
        json.dump(chars, open(jpath, 'w'), ensure_ascii=False, indent=2)
        print(f'  → {jpath}')
        # etiquetas EN ORDEN DE LECTURA (para el grafo secuencial)
        names = {cid: d_['name'] for cid, d_ in info.items()}
        lpath = OUT_DIR / f'labels_{tag}.pkl'
        pickle.dump({'labels': labels, 'pages': page_ids, 'names': names}, open(lpath, 'wb'))
        print(f'  → {lpath}')

        # FIRMA VISUAL por personaje: centroide (media de los vectores de sus recortes)
        # → permite, dada una página nueva, asignar cada recorte al personaje más cercano
        feats_n = normalize(features)
        centroids = {}
        for cid, d_ in info.items():
            idx = [k for k in range(len(labels)) if labels[k] == cid]
            cent = feats_n[idx].mean(0)
            cent /= (np.linalg.norm(cent) + 1e-9)
            centroids[cid] = {'name': d_['name'], 'count': len(idx),
                              'centroid': cent.astype(np.float32)}
        cpath = OUT_DIR / f'centroids_{tag}.pkl'
        pickle.dump(centroids, open(cpath, 'wb'))
        print(f'  → {cpath}')
        tag += '_reparto'

    # 6. Visualización
    out_png = OUT_DIR / f'clusters_hybrid_{tag}.png'
    save_grid(imgs, labels, strings, out_png, names=locals().get('names'))
    # espejo: copia la imagen final también a test_clusters/{VOL_ID}/  (NO_PROJECT=1 lo desactiva)
    mirror = Path('/home/msiles/project/test_clusters') / VOL_ID
    if os.environ.get('NO_PROJECT') != '1' and mirror.resolve() != OUT_DIR.resolve():
        mirror.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(out_png, mirror / out_png.name)
        print(f'  → (espejo) {mirror / out_png.name}')
    print('Hecho.')

if __name__ == '__main__':
    main()