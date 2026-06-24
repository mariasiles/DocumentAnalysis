#!/usr/bin/env python3
"""
Pipeline de clustering visual de nombres por volumen.
  1. Proyección → boundary columna izquierda (igual que test_projection.py)
  2. BLLA → líneas en el crop izquierdo
  3. ODAOCR encoder (hw_expert) → features por línea
  4. AgglomerativeClustering (complete, umbral fijo) → fragmentos puros
  5. Guarda: clusters.png + medoides (imágenes) + JSON con rutas
"""
import sys
sys.path.insert(0, '/home/msiles/project/ODAOCR')

import pickle, os
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize
import torch
import torchvision.transforms as T

torch.backends.cudnn.enabled = False

from kraken import blla
from constructors import prepare_model

# ── Config ────────────────────────────────────────────────────────────────────
VOL_ID     = os.environ.get('VOL_ID', '0000007752')
DEVICE     = 'cuda:0'
CHECKPOINT = os.environ.get('CHECKPOINT',
    '/data/113-1/users/msiles/models/hw_expert_from_funsd.pt')   # copia propia (amolina movió la suya)
ORIG_DIR   = Path(f'/data/123-1/datasets/AnyScript/original/{VOL_ID}')
BINA_DIR   = Path(f'/data/123-1/datasets/AnyScript/binarized/{VOL_ID}')
OUT_BASE   = os.environ.get('OUT_BASE', '/home/msiles/project/test_clusters')
OUT_DIR    = Path(OUT_BASE) / VOL_ID

STAGE1_THRESH = float(os.environ.get('THRESH', '0.30'))
BLOCK         = int(os.environ.get('BLOCK', '-1'))   # -1 = encoder hook original; 0-11 = capa ViT intermedia
USE_TRIDIS    = os.environ.get('TRIDIS', '0') == '1'  # 1 = usar TRIDIS en vez de ODAOCR
NAME_WIDTH    = int(os.environ.get('NAME_WIDTH', '400'))  # px de ancho del recorte del nombre
TOP_MARGIN    = int(os.environ.get('TOP_MARGIN', '34'))   # px por encima de la línea base (sube para no cortar mayúsculas)
BOT_MARGIN    = int(os.environ.get('BOT_MARGIN', '30'))   # px por debajo (rabos: g, j, p, q)
LEFT_PAD      = int(os.environ.get('LEFT_PAD', '18'))     # px a la izquierda del primer trazo
SMOOTH_WIN    = 30

# ── Proyección (igual que test_projection.py) ─────────────────────────────────
def vertical_profile(arr):
    dark = (arr == 0).astype(np.float32)
    return np.convolve(dark.mean(axis=0), np.ones(SMOOTH_WIN) / SMOOTH_WIN, mode='same')

def find_name_boundary(profile, x_start, x_end, total_width):
    sub    = profile[x_start:x_end]
    page_w = x_end - x_start
    fallback = x_start + min(int(total_width * 0.12), int(page_w * 0.25))
    if sub.max() < 0.02:
        return fallback
    smoothed = np.convolve(sub, np.ones(40) / 40, mode='same')
    deriv    = np.diff(smoothed[int(page_w*0.10):int(page_w*0.45)])
    if not len(deriv):
        return fallback
    idx    = int(np.argmax(deriv))
    result = x_start + int(page_w * 0.10) + idx
    pct    = (result - x_start) / page_w
    if deriv[idx] >= 0.001 and 0.08 <= pct <= 0.45:
        return result
    return fallback

def get_boundaries(bina_path, page_w, page_h):
    """Devuelve lista de (x_start, boundary) — una entrada por página física.
    Para dobles páginas landscape devuelve dos entradas (izq y der)."""
    is_double = page_w > page_h * 1.2
    halves = [(0, page_w // 2), (page_w // 2, page_w)] if is_double else [(0, page_w)]

    if bina_path.exists():
        im      = Image.open(bina_path).convert('L')
        arr     = np.array(im)
        profile = vertical_profile(arr)
        bw, bh  = im.width, im.height
    else:
        profile, bw = None, page_w

    results = []
    for x_start, x_end in halves:
        if profile is not None:
            b = find_name_boundary(profile, x_start, x_end, bw)
        else:
            half_w   = x_end - x_start
            b = x_start + min(int(page_w * 0.12), int(half_w * 0.25))
        results.append((x_start, b))
    return results

# ── TRIDIS encoder ───────────────────────────────────────────────────────────
def load_tridis():
    from transformers import VisionEncoderDecoderModel, ViTImageProcessor
    full = VisionEncoderDecoderModel.from_pretrained('magistermilitum/tridis_HTR', local_files_only=True)
    encoder = full.encoder.to(DEVICE).eval()
    extractor = ViTImageProcessor.from_pretrained('magistermilitum/tridis_HTR', local_files_only=True)
    return encoder, extractor

def get_features_tridis(model_processor, pil_images):
    encoder, extractor = model_processor
    feats = []
    with torch.no_grad():
        for img in pil_images:
            inputs = extractor(images=img.convert('RGB'), return_tensors='pt')
            pixel_values = inputs['pixel_values'].to(DEVICE)
            out = encoder(pixel_values=pixel_values)
            feats.append(out.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy())
    return np.array(feats)

# ── ODAOCR encoder ────────────────────────────────────────────────────────────
def load_model():
    model = prepare_model(5344, device=DEVICE, load_checkpoint=True,
                          checkpoint_name=CHECKPOINT)
    model.eval()
    return model

def get_features(model, pil_images):
    to_tensor = T.Compose([
        T.PILToTensor(),
        lambda x: (x - x.min()) / max(float(x.max() - x.min()), 0.01),
    ])
    hook_out = {}

    if BLOCK >= 0:
        # Capa intermedia del ViT → todos los tokens aplanados → (197*768,)
        def hook_fn(m, inp, out):
            hook_out['f'] = out.flatten(1).detach().cpu()  # (B, 197*768)
        hook = model.encoder.model.module.vitstr.blocks[BLOCK].register_forward_hook(hook_fn)
    else:
        # Comportamiento original: encoder completo → 25 tokens aplanados → (19200,)
        def hook_fn(m, i, o):
            hook_out['f'] = o['features'].detach().cpu()
        hook = model.encoder.register_forward_hook(hook_fn)

    feats = []
    with torch.no_grad():
        for img in pil_images:
            im = img.convert('L')
            r  = min(200 / im.width, 50 / im.height)
            w  = max(1, int(im.width * r))
            h  = max(1, int(im.height * r))
            im = im.resize((w, h), Image.LANCZOS)
            canvas = Image.new('L', (200, 50), 255)
            canvas.paste(im, (0, 0))
            canvas = canvas.resize((224, 224)).convert('RGB')
            t = {'full_images': to_tensor(canvas)[None].to(DEVICE)}
            model(t)
            if BLOCK >= 0:
                feats.append(hook_out['f'].squeeze(0).numpy())  # (768,)
            else:
                feats.append(hook_out['f'].squeeze(1).flatten().numpy())  # (19200,)
    hook.remove()
    return np.array(feats)

# ── Visualización ─────────────────────────────────────────────────────────────
def save_grid(imgs, labels, path, cell_h=65, cell_w=280, cols=6):
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
    except Exception:
        font = ImageFont.load_default()

    def fit(im):
        im = im.convert('RGB')
        r  = min(cell_w / im.width, cell_h / im.height)
        w  = max(1, int(im.width * r))
        h  = max(1, int(im.height * r))
        im = im.resize((w, h), Image.LANCZOS)
        cell = Image.new('RGB', (cell_w, cell_h), (255, 255, 255))
        cell.paste(im, (0, 0))
        return cell

    rows = []
    for cid in sorted(set(labels)):
        group = [im for im, l in zip(imgs, labels) if l == cid]
        label = f'Cluster {cid}  —  {len(group)} recortes' if cid >= 0 else f'RUIDO  —  {len(group)}'
        hdr = Image.new('RGB', (cell_w * cols, 20), (230, 230, 230))
        ImageDraw.Draw(hdr).text((4, 2), label,
            fill=(0, 110, 0) if cid >= 0 else (180, 0, 0), font=font)
        rows.append(hdr)
        cells = [fit(im) for im in group]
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

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Volumen: {VOL_ID}')

    # ── 1. Recoger imágenes de nombres ────────────────────────────────────────
    feat_tag = 'tridis' if USE_TRIDIS else (f'block{BLOCK}' if BLOCK >= 0 else 'encoder')
    cache = OUT_DIR / f'feats_{feat_tag}.pkl'
    if cache.exists():
        print('Cargando caché...')
        with open(cache, 'rb') as f:
            d = pickle.load(f)
        line_imgs, page_ids, features = d['imgs'], d['pages'], d['features']
    else:
        pages = sorted(ORIG_DIR.glob('*.png'),
                       key=lambda p: int(p.stem.split('_')[-1]))
        pages = [p for p in pages if int(p.stem.split('_')[-1]) >= 3]
        print(f'{len(pages)} páginas')

        line_imgs, page_ids = [], []
        for page_path in pages:
            bina_path = BINA_DIR / page_path.name
            try:
                im_full  = Image.open(page_path).convert('L')
                pw, ph   = im_full.size
                bounds   = get_boundaries(bina_path, pw, ph)
                n = 0
                for x_start, boundary in bounds:
                    if boundary - x_start < 10:
                        continue
                    im_crop = im_full.crop((x_start, 0, boundary, ph))
                    seg = blla.segment(im_crop, device=DEVICE)
                    for line in seg.lines:
                        if not line.baseline:
                            continue
                        xs = [p[0] for p in line.baseline]
                        ys = [p[1] for p in line.baseline]
                        x0 = max(0, min(xs) - LEFT_PAD)
                        x1 = min(x0 + NAME_WIDTH, im_crop.width)
                        y0 = max(0, min(ys) - TOP_MARGIN)
                        y1 = min(im_crop.height, max(ys) + BOT_MARGIN)
                        if x1 - x0 < 10 or y1 - y0 < 5:
                            continue
                        line_imgs.append(im_crop.crop((x0, y0, x1, y1)))
                        page_ids.append(page_path.name)
                        n += 1
                bound_str = ', '.join(f'{xs}→{b}px' for xs, b in bounds)
                print(f'  {page_path.name}: {n} líneas ({bound_str})')
            except Exception as e:
                print(f'  {page_path.name}: ERROR {e}')

        print(f'\nExtrayendo features para {len(line_imgs)} líneas...')
        if USE_TRIDIS:
            model = load_tridis()
            features = get_features_tridis(model, line_imgs)
        else:
            model = load_model()
            features = get_features(model, line_imgs)
        with open(cache, 'wb') as f:
            pickle.dump({'imgs': line_imgs, 'pages': page_ids,
                         'features': features}, f)
        print('Features guardadas en caché.')

    # ── 2. Clustering ─────────────────────────────────────────────────────────
    feats_norm = normalize(features)
    agg = AgglomerativeClustering(
        n_clusters=None, metric='cosine',
        linkage='complete', distance_threshold=STAGE1_THRESH)
    labels = agg.fit_predict(feats_norm)

    # marcar singletons como ruido
    from collections import Counter
    sizes  = Counter(labels)
    labels = np.array([l if sizes[l] >= 2 else -1 for l in labels])
    n_cl   = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())
    print(f'\nClusters: {n_cl} | Ruido: {n_noise}/{len(labels)}')

    # ── 3. Visualización ──────────────────────────────────────────────────────
    save_grid(line_imgs, labels, OUT_DIR / f'clusters_{feat_tag}_thresh{STAGE1_THRESH:.2f}.png')
    print('Hecho.')

if __name__ == '__main__':
    main()