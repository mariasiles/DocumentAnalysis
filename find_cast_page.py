#!/usr/bin/env python3
"""
Detecta la página de DRAMATIS PERSONAE (lista de personajes) de un volumen, sin GPU.

Señal de layout: la página de reparto tiene un patrón distinto al diálogo:
  - líneas CORTAS (nombres sueltos, no texto a línea completa)
  - MUCHO blanco (baja densidad de tinta)
  - pocas líneas
  - suele estar al principio
Puntúa las primeras N páginas por "cast-likeness" y devuelve la mejor.
(Opcional: si hay OCR, se puede añadir keyword PERSONAS/REPARTO; aquí solo layout.)

Uso:
  VOL_ID=0000218538 python find_cast_page.py
  (imprime ranking; la 1ª es la candidata a página de reparto)
"""
import os, glob, sys
import numpy as np
from PIL import Image

USE_TRIDIS = os.environ.get('USE_TRIDIS', '0') == '1'   # confirmar candidata leyendo el encabezado
TOPK       = int(os.environ.get('TOPK', '4'))           # nº de candidatas por layout que se leen
# palabras de encabezado de lista de personajes (TRIDIS lee con erratas, basta el prefijo)
CAST_KW = ('persona', 'personag', 'personaj', 'interlocut', 'reparto',
           'figuras', 'hablan', 'dramatis', 'intervienen')

def header_text(path, model, extractor, tokenizer, band=0.20, nstrips=4):
    """Lee la franja superior de la página con TRIDIS (la zona del encabezado)."""
    import torch
    im = Image.open(path).convert('RGB'); w, h = im.size
    top = im.crop((0, 0, w, int(h * band)))
    out = []
    # mirar página entera + mitad izq + mitad der (el encabezado suele ir centrado en una mitad)
    for x0, x1 in [(0, w), (0, w // 2), (w // 2, w)]:
        sub = top.crop((x0, 0, x1, top.height)); sh = max(1, sub.height // nstrips)
        for k in range(nstrips):
            strip = sub.crop((0, k * sh, sub.width, (k + 1) * sh))
            try:
                pv = extractor(images=strip, return_tensors='pt').pixel_values.to('cuda')
                ids = model.generate(pv, max_new_tokens=24)
                out.append(tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip().lower())
            except Exception:
                pass
    return ' '.join(out)

VOL_ID = os.environ.get('VOL_ID', '0000218538')
ORIG   = os.environ.get('ORIG', '/data/123-1/datasets/AnyScript/original')
NFIRST = int(os.environ.get('NFIRST', '10'))   # mira las N primeras páginas (>=pág 3)
DARK   = float(os.environ.get('DARK', '0.5'))  # umbral relativo de "tinta"
MINDEN = float(os.environ.get('MINDEN', '0.015'))  # densidad mínima: por debajo = página en blanco
MINLIN = int(os.environ.get('MINLIN', '4'))        # nº mínimo de líneas reales (un sello/marca da 1-2)

def _geom_half(ink):
    """Geometría de las líneas de una región: detecta bandas de texto y mide su forma."""
    H, W = ink.shape
    row_ink = ink.sum(axis=1)
    active = row_ink > (0.01 * W)
    bands = []; r0 = None
    for i, v in enumerate(active):
        if v and r0 is None: r0 = i
        elif (not v) and r0 is not None: bands.append((r0, i)); r0 = None
    if r0 is not None: bands.append((r0, len(active)))
    widths, xstarts, xends = [], [], []
    for a0, a1 in bands:
        if a1 - a0 < 3: continue                       # banda muy fina = ruido
        col = ink[a0:a1].sum(axis=0) > 0
        xs = np.where(col)[0]
        if len(xs) < 2: continue
        x0, x1 = xs.min(), xs.max()
        if (x1 - x0) < 0.02 * W: continue
        widths.append((x1 - x0) / W); xstarts.append(x0 / W); xends.append(x1 / W)
    n = len(widths)
    if n == 0:
        return dict(nlines=0, med_width=1.0, xstart_std=1.0, right_empty=0.0, gscore=0.0)
    med_width  = float(np.median(widths))             # líneas cortas -> pequeño
    xstart_std = float(np.std(xstarts))               # columna alineada -> pequeño
    right_empty = 1.0 - float(np.median(xends))       # lado derecho vacío -> grande
    short    = max(0.0, 1.0 - med_width / 0.40)
    aligned  = max(0.0, 1.0 - xstart_std / 0.12)
    rgt      = min(1.0, right_empty / 0.45)
    multi    = 1.0 if 4 <= n <= 35 else (0.5 if n >= 2 else 0.0)
    gscore = 0.40 * short + 0.25 * aligned + 0.20 * rgt + 0.15 * multi
    return dict(nlines=n, med_width=med_width, xstart_std=xstart_std, right_empty=right_empty, gscore=gscore)

def analyze(path):
    im = Image.open(path).convert('L')
    a = np.asarray(im, dtype=np.float32) / 255.0
    h, w = a.shape
    thr = a.mean() - 0.18
    ink = a < thr
    density = float(ink.mean())
    # doble página apaisada -> analizar mitades; la lista suele estar en una sola mitad
    halves = [(0, w // 2), (w // 2, w)] if w > 1.2 * h else [(0, w)]
    best = None
    for x0, x1 in halves:
        g = _geom_half(ink[:, x0:x1])
        if best is None or g['gscore'] > best['gscore']:
            best = g
    best['density'] = density
    return best

def main():
    pages = sorted((p for p in glob.glob(f'{ORIG}/{VOL_ID}/*.png')
                    if int(p.split('_')[-1].split('.')[0]) >= 3),
                   key=lambda p: int(p.split('_')[-1].split('.')[0]))[:NFIRST]
    if not pages:
        print('sin páginas'); return
    # analizar todas y guardar en orden de página
    seq = []
    for p in pages:
        try:
            m = analyze(p)
        except Exception:
            continue
        pg = int(p.split('_')[-1].split('.')[0])
        seq.append((pg, p, m))
    if not seq:
        print('sin páginas analizables'); return

    # transición BLANCO -> CONTENIDO: primera página no-blanca tras las blancas iniciales
    t = 0
    while t < len(seq) and seq[t][2]['nlines'] < MINLIN:   # blanco = pocas líneas reales (ignora sellos)
        t += 1
    if t >= len(seq):                       # todo blanco -> no acotar, usar todas
        window = seq
        print(f'== {VOL_ID}: (todo casi blanco) ==')
    else:
        window = seq[t:t + 3]               # las 3 páginas justo tras el blanco
        print(f'== {VOL_ID}: contenido empieza en pág {seq[t][0]} -> miro pág '
              f'{", ".join(str(s[0]) for s in window)} ==')

    scored = []
    for pg, p, m in window:
        if m['nlines'] < MINLIN:
            continue
        white = max(0.0, 1.0 - m['density'] / 0.09)    # baja densidad (lista tiene mucho blanco)
        first = 1.0 if (pg, p, m) == window[0] else 0.5  # la 1ª tras el blanco es la más probable
        score = 0.55 * m['gscore'] + 0.27 * white + 0.18 * first
        scored.append((score, pg, p, m))
    scored.sort(reverse=True)
    for s, pg, p, m in scored:
        print(f'  pág {pg:>3}  score={s:.2f}  (geom={m["gscore"]:.2f} dens={m["density"]:.3f} '
              f'líneas={m["nlines"]} ancho_med={m["med_width"]:.2f})')
    if not scored:
        print('sin candidatas'); return

    best_pg, best_path = scored[0][1], scored[0][2]
    via = 'layout'

    # ── confirmación por keyword: lee el encabezado de las top-K con TRIDIS ──
    if USE_TRIDIS:
        import torch
        from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
        model = VisionEncoderDecoderModel.from_pretrained(
            'magistermilitum/tridis_HTR', local_files_only=True).to('cuda').eval()
        extr = ViTImageProcessor.from_pretrained('magistermilitum/tridis_HTR', local_files_only=True)
        tok  = AutoTokenizer.from_pretrained('magistermilitum/tridis_HTR', local_files_only=True)
        hit = None
        with torch.no_grad():
            for s, pg, p, m in scored[:TOPK]:
                txt = header_text(p, model, extr, tok)
                kw = next((k for k in CAST_KW if k in txt), None)
                print(f'  [keyword] pág {pg}: "{txt[:60]}" {"-> ✓ "+kw if kw else ""}')
                if kw and hit is None:
                    hit = (pg, p, kw)
        if hit:
            best_pg, best_path, via = hit[0], hit[1], f'keyword:{hit[2]}'

    print(f'\nMejor candidata: página {best_pg}  ({best_path.split("/")[-1]})  [{via}]')

if __name__ == '__main__':
    main()