#!/usr/bin/env python3
# Ejecutar con: CUDA_VISIBLE_DEVICES=1 /data/113-1/users/msiles/envs/vllm/bin/python run_pipeline.py
"""
Pipeline completo para todos los volúmenes AnyScript.
Por cada volumen:
  1. Proyección + BLLA → recortes de nombres
  2. ODAOCR encoder + PCA → features
  3. AgglomerativeClustering → clusters puros
  4. Medoide por cluster → imagen representativa
  5. Qwen3-VL (con contexto de la obra) → etiqueta de texto
  6. Fuzzy merge (Levenshtein relativo) → personajes finales
  7. Medoide de medoides → feature vector representativo por personaje
  7. Guarda: /data/113-1/users/msiles/anyscript_characters/characters/{vol_id}.json
  8. Borra caché feats.pkl
"""
import sys
sys.path.insert(0, '/home/msiles/project/ODAOCR')

import os, pickle, json, re
import numpy as np
from pathlib import Path
from PIL import Image
from collections import Counter, defaultdict
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_distances
import torch
import torchvision.transforms as T

torch.backends.cudnn.enabled = False

from kraken import blla
from constructors import prepare_model

# ── Paths ─────────────────────────────────────────────────────────────────────
ORIG_BASE   = Path('/data/123-1/datasets/AnyScript/original')
BINA_BASE   = Path('/data/123-1/datasets/AnyScript/binarized')
CATALOG     = Path('/data/123-1/datasets/AnyScript/full_catalog_data.json')
OUT_BASE    = Path('/data/113-1/users/msiles/anyscript_characters')
CHARS_DIR   = OUT_BASE / 'characters'
CACHE_DIR   = OUT_BASE / 'cache'
LOGS_DIR    = OUT_BASE / 'logs'
PROGRESS    = LOGS_DIR / 'progress.json'

DEVICE      = 'cuda:0'
CHECKPOINT  = '/data/113-2/users/amolina/oda_ocr_all/hw_expert_from_funsd_hw_expert_from_funsd.pt'
QWEN_PATH   = '/data/151-1/users/shared_cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'

STAGE1_THRESH  = 0.30
NAME_WIDTH     = 170
SMOOTH_WIN     = 30
MIN_APARICIONES = 3   # descarta personajes con < 3 apariciones (ruido)

# ── Proyección ────────────────────────────────────────────────────────────────
def vertical_profile(arr):
    dark = (arr == 0).astype(np.float32)
    return np.convolve(dark.mean(axis=0), np.ones(SMOOTH_WIN)/SMOOTH_WIN, mode='same')

def find_name_boundary(profile, x_start, x_end, total_width):
    sub    = profile[x_start:x_end]
    page_w = x_end - x_start
    fallback = x_start + min(int(total_width*0.12), int(page_w*0.25))
    if sub.max() < 0.02: return fallback
    smoothed = np.convolve(sub, np.ones(40)/40, mode='same')
    deriv    = np.diff(smoothed[int(page_w*0.10):int(page_w*0.45)])
    if not len(deriv): return fallback
    idx    = int(np.argmax(deriv))
    result = x_start + int(page_w*0.10) + idx
    pct    = (result - x_start) / page_w
    if deriv[idx] >= 0.001 and 0.08 <= pct <= 0.45: return result
    return fallback

def get_boundary(bina_path):
    im  = Image.open(bina_path).convert('L')
    arr = np.array(im)
    W, H = im.width, im.height
    profile = vertical_profile(arr)
    if W > H * 1.2:
        return find_name_boundary(profile, 0, W//2, W)
    return find_name_boundary(profile, 0, W, W)

# ── ODAOCR encoder ────────────────────────────────────────────────────────────
def load_encoder():
    model = prepare_model(5344, device=DEVICE, load_checkpoint=True,
                          checkpoint_name=CHECKPOINT)
    model.eval()
    return model

def get_features(model, pil_images):
    to_tensor = T.Compose([
        T.PILToTensor(),
        lambda x: (x - x.min()) / max(float(x.max()-x.min()), 0.01),
    ])
    hook_out = {}
    def hook_fn(m, i, o): hook_out['f'] = o['features'].detach().cpu()
    hook = model.encoder.register_forward_hook(hook_fn)
    feats = []
    with torch.no_grad():
        for img in pil_images:
            im = img.convert('L')
            r  = 50 / im.height
            w  = max(1, int(im.width * r))
            im = im.resize((w, 50), Image.LANCZOS)
            canvas = Image.new('L', (200, 50), 255)
            canvas.paste(im.crop((0, 0, min(w,200), 50)), (0,0))
            canvas = canvas.resize((224,224)).convert('RGB')
            t = {'full_images': to_tensor(canvas)[None].to(DEVICE)}
            model(t)
            feats.append(hook_out['f'].squeeze(1).flatten().numpy())
    hook.remove()
    return np.array(feats)

# ── Clustering ────────────────────────────────────────────────────────────────
def cluster_features(features):
    n_pca = min(64, features.shape[0]-1, features.shape[1])
    feats_pca  = PCA(n_components=n_pca, random_state=42).fit_transform(features)
    feats_norm = normalize(feats_pca)
    agg = AgglomerativeClustering(n_clusters=None, metric='cosine',
        linkage='complete', distance_threshold=STAGE1_THRESH)
    labels = agg.fit_predict(feats_norm)
    sizes  = Counter(labels)
    labels = np.array([l if sizes[l] >= 2 else -1 for l in labels])
    return labels, feats_norm

def get_medoid(indices, feats_norm):
    sub  = feats_norm[indices]
    dist = cosine_distances(sub)
    return indices[int(np.argmin(dist.mean(axis=1)))]

# ── Qwen ──────────────────────────────────────────────────────────────────────
def load_qwen():
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN_PATH, torch_dtype='auto', device_map=DEVICE)
    model.eval()
    processor = AutoProcessor.from_pretrained(QWEN_PATH)
    return model, processor, process_vision_info

def build_prompt(meta):
    title_full = meta.get('title', '')
    title = re.sub(r'\s*/.*', '', title_full).strip()
    author_m = re.search(r'/\s*(?:por\s+(?:el\s+\w+\s+)?)?(.+?)(?:\[|$)', title_full, re.I)
    author = author_m.group(1).strip() if author_m else ''
    year   = (meta.get('date') or [''])[0]
    siglo  = 'XVI' if year and int(year[:4]) < 1600 else 'XVII'
    ctx = f'la obra "{title}"' if title else 'una obra de teatro español'
    if author: ctx += f' de {author}'
    if year:   ctx += f' ({year})'
    return (
        f"Eres un experto en manuscritos teatrales españoles del siglo {siglo}. "
        f"Esta imagen pertenece a {ctx}. "
        "Muestra la abreviatura de un nombre de personaje escrita a mano "
        "en la columna izquierda del manuscrito. "
        "Escribe ÚNICAMENTE el nombre o abreviatura que ves, sin explicación."
    )

def ask_qwen(model, processor, process_vision_info, pil_img, prompt):
    w, h = pil_img.size
    img_up = pil_img.resize((w*4, h*4), Image.LANCZOS).convert('RGB')
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': img_up},
        {'type': 'text',  'text': prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=20)
    trimmed = ids[:, inputs['input_ids'].shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

# ── Fuzzy merge ───────────────────────────────────────────────────────────────
def norm(s): return re.sub(r'[^a-záéíóúüñ]', '', s.strip().lower())

def lev(a, b):
    if len(a) < len(b): a, b = b, a
    row = list(range(len(b)+1))
    for c in a:
        nr = [row[0]+1]
        for j, d in enumerate(b): nr.append(min(nr[-1]+1, row[j+1]+1, row[j]+(c!=d)))
        row = nr
    return row[-1]

def fuzzy_merge(labels_map, page_ids, labels):
    name_to_cids = defaultdict(list)
    for cid, v in labels_map.items():
        n = norm(v)
        if len(n) >= 4: name_to_cids[n].append(cid)
    names = sorted(name_to_cids.keys())
    parent = {n: n for n in names}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y): parent[find(x)] = find(y)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            if lev(a,b)/max(len(a),len(b)) <= 0.45: union(a, b)
    groups = defaultdict(list)
    for n in names: groups[find(n)].append(n)
    merged = {}
    for root, members in groups.items():
        all_cids = [c for m in members for c in name_to_cids[m]]
        pages = set()
        for cid in all_cids:
            for idx in np.where(labels == cid)[0]: pages.add(page_ids[idx])
        total = int(sum((labels==cid).sum() for cid in all_cids))
        canonical = max(members, key=lambda m: sum((labels==c).sum() for c in name_to_cids[m]))
        merged[canonical] = {
            'variants': sorted(set(members)),
            'clusters': sorted(set(int(c) for c in all_cids)),
            'n_apariciones': total,
            'paginas': sorted(pages),
        }
    return merged

# ── Procesar un volumen ───────────────────────────────────────────────────────
def process_volume(vol_id, encoder, qwen_tuple, catalog):
    print(f'\n{"="*60}\n{vol_id}')
    orig_dir = ORIG_BASE / vol_id
    bina_dir = BINA_BASE / vol_id
    cache_path = CACHE_DIR / vol_id / 'feats.pkl'

    # 1. Extraer o cargar features
    if cache_path.exists():
        print('  Cargando caché...')
        with open(cache_path, 'rb') as f:
            d = pickle.load(f)
        line_imgs, page_ids, features = d['imgs'], d['pages'], d['features']
    else:
        pages = sorted(orig_dir.glob('*.png'),
                       key=lambda p: int(p.stem.split('_')[-1]))
        pages = [p for p in pages if int(p.stem.split('_')[-1]) >= 3]
        if not pages:
            raise ValueError('Sin páginas')
        print(f'  {len(pages)} páginas')
        line_imgs, page_ids = [], []
        for page_path in pages:
            bina_path = bina_dir / page_path.name
            try:
                boundary = get_boundary(bina_path) if bina_path.exists() \
                           else int(Image.open(page_path).width * 0.20)
                im_orig = Image.open(page_path).convert('L')
                im_crop = im_orig.crop((0, 0, boundary, im_orig.height))
                seg = blla.segment(im_crop, device=DEVICE)
                for line in seg.lines:
                    if not line.baseline: continue
                    xs = [p[0] for p in line.baseline]
                    ys = [p[1] for p in line.baseline]
                    x0 = max(0, min(xs)-8)
                    x1 = min(x0+NAME_WIDTH, im_crop.width)
                    y0 = max(0, min(ys)-12)
                    y1 = min(im_crop.height, max(ys)+15)
                    if x1-x0 < 10 or y1-y0 < 5: continue
                    line_imgs.append(im_crop.crop((x0,y0,x1,y1)))
                    page_ids.append(page_path.name)
            except Exception as e:
                print(f'    {page_path.name}: {e}')
        if not line_imgs:
            raise ValueError('Sin líneas extraídas')
        print(f'  Extrayendo features para {len(line_imgs)} líneas...')
        features = get_features(encoder, line_imgs)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump({'imgs': line_imgs, 'pages': page_ids, 'features': features}, f)

    # 2. Clustering
    labels, feats_norm = cluster_features(features)
    cluster_ids = sorted(set(labels) - {-1})
    print(f'  Clusters: {len(cluster_ids)} | Ruido: {int((labels==-1).sum())}/{len(labels)}')
    if not cluster_ids:
        raise ValueError('Sin clusters')

    # 3. Medoides (imagen + feature vector original)
    medoid_imgs, medoid_ids, medoid_feats = [], [], []
    for cid in cluster_ids:
        idxs = np.where(labels == cid)[0]
        mid  = get_medoid(idxs, feats_norm)
        medoid_imgs.append(line_imgs[mid])
        medoid_ids.append(cid)
        medoid_feats.append(features[mid])          # vector 19200-dim original
    medoid_feats_map = {cid: f for cid, f in zip(medoid_ids, medoid_feats)}

    # 4. Qwen
    model, processor, process_vision_info = qwen_tuple
    meta   = catalog.get(vol_id, {})
    prompt = build_prompt(meta)
    labels_map = {}
    for i, (cid, img) in enumerate(zip(medoid_ids, medoid_imgs)):
        label = ask_qwen(model, processor, process_vision_info, img, prompt)
        labels_map[int(cid)] = label
    print(f'  Qwen: {len(labels_map)} etiquetas')

    # 5. Fuzzy merge
    merged = fuzzy_merge(labels_map, page_ids, labels)
    before = len(merged)
    merged = {k: v for k, v in merged.items() if v['n_apariciones'] >= MIN_APARICIONES}
    print(f'  Filtro frecuencia: {before} → {len(merged)} personajes (≥{MIN_APARICIONES} apariciones)')

    # 6. Feature vector por personaje = medoide de medoides de sus clusters
    char_feats = {}
    for char_name, info in merged.items():
        vecs = [medoid_feats_map[cid] for cid in info['clusters'] if cid in medoid_feats_map]
        if not vecs:
            continue
        if len(vecs) == 1:
            char_feats[char_name] = vecs[0]
        else:
            mat = np.array(vecs)
            dists = cosine_distances(mat, mat).mean(axis=1)
            char_feats[char_name] = mat[int(np.argmin(dists))]

    # 7. Guardar JSON + npz
    title_full = meta.get('title', '')
    author_m = re.search(r'/\s*(?:por\s+(?:el\s+\w+\s+)?)?(.+?)(?:\[|$)', title_full, re.I)
    output = {
        'vol_id': vol_id,
        'metadata': {
            'title':      re.sub(r'\s*/.*', '', title_full).strip(),
            'author':     author_m.group(1).strip() if author_m else '',
            'year':       (meta.get('date') or [None])[0],
            'categories': meta.get('categories', []),
        },
        'characters': merged,
    }
    out_path = CHARS_DIR / f'{vol_id}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    np.savez_compressed(CHARS_DIR / f'{vol_id}_feats.npz', **{
        k.replace(' ', '_'): v for k, v in char_feats.items()
    })
    print(f'  → {out_path}  ({len(merged)} personajes, {len(char_feats)} con features)')

    # 8. Borrar caché
    if cache_path.exists():
        cache_path.unlink()
        cache_path.parent.rmdir() if not any(cache_path.parent.iterdir()) else None

    return len(merged)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    for d in [CHARS_DIR, CACHE_DIR, LOGS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Cargar progreso
    if PROGRESS.exists():
        with open(PROGRESS) as f: progress = json.load(f)
    else:
        progress = {'done': [], 'errors': {}}

    # Catálogo
    with open(CATALOG) as f: catalog = json.load(f)

    # Volúmenes disponibles (solo teatro manuscrito)
    all_vols = sorted(
        v for v in catalog
        if 'Manuscritos Teatro' in catalog[v].get('categories', [])
        and (ORIG_BASE / v).exists()
    )
    pending = [v for v in all_vols if v not in progress['done'] and v not in progress['errors']]
    max_vols = int(os.environ.get('MAX_VOLS', len(pending)))
    pending = pending[:max_vols]
    print(f'Total: {len(all_vols)} | Hechos: {len(progress["done"])} | '
          f'Errores: {len(progress["errors"])} | Pendientes: {len(pending)}')

    # Cargar modelos una sola vez
    print('Cargando ODAOCR encoder...')
    encoder = load_encoder()
    print('Cargando Qwen3-VL-8B...')
    qwen_tuple = load_qwen()

    # Procesar
    for vol_id in pending:
        try:
            process_volume(vol_id, encoder, qwen_tuple, catalog)
            progress['done'].append(vol_id)
        except Exception as e:
            print(f'  ERROR {vol_id}: {e}')
            progress['errors'][vol_id] = str(e)
        # Guardar progreso tras cada volumen
        with open(PROGRESS, 'w') as f:
            json.dump(progress, f, indent=2)

    print(f'\nFin. Procesados: {len(progress["done"])} | Errores: {len(progress["errors"])}')

if __name__ == '__main__':
    main()