"""
Detecta la columna de personajes en páginas dobles de teatro
usando perfil de proyección vertical.

Cada imagen es un doble folio (libro abierto):
  1. Detecta el pliegue central → separa página izq y der
  2. En cada página busca el punto donde la densidad sube
     (zona nombres → zona diálogo)

Salidas:
    samples_projection/  → imágenes con columnas marcadas + perfil
"""

import json
import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DATASET_DIR = Path("/data/123-1/datasets/AnyScript/binarized")
TEATRO_IDS  = Path("/data/113-1/users/msiles/teatro_ids.json")
OUTPUT_DIR  = Path("/home/msiles/project/samples_projection")
NUM_PAGES   = 45
RANDOM_SEED = 123
SMOOTH_WIN  = 30


def vertical_profile(arr: np.ndarray) -> np.ndarray:
    dark = (arr == 0).astype(np.float32)
    profile = dark.mean(axis=0)
    kernel = np.ones(SMOOTH_WIN) / SMOOTH_WIN
    return np.convolve(profile, kernel, mode='same')


def find_fold(width: int) -> int:
    """División exacta por el centro — más simple y predecible."""
    return width // 2


def find_name_boundary(profile: np.ndarray, x_start: int, x_end: int,
                       total_width: int) -> int:
    """
    Detecta el límite nombres/diálogo usando el perfil de densidad de píxeles.
    Busca la primera subida pronunciada del perfil (máxima derivada)
    en la franja 18-28% de la mitad de página.
    Fallback: mín(12% del total, 25% de la mitad).
    """
    sub = profile[x_start:x_end]
    page_w = x_end - x_start
    fallback = x_start + min(int(total_width * 0.12), int(page_w * 0.25))

    if sub.max() < 0.02:
        return fallback

    search_lo = int(page_w * 0.10)
    search_hi = int(page_w * 0.45)

    kernel = np.ones(40) / 40
    smoothed = np.convolve(sub, kernel, mode='same')
    deriv = np.diff(smoothed[search_lo:search_hi])

    if len(deriv) == 0:
        return fallback

    max_idx = int(np.argmax(deriv))
    max_grad = deriv[max_idx]
    result = x_start + search_lo + max_idx
    result_pct = (result - x_start) / page_w

    if max_grad >= 0.0010 and 0.08 <= result_pct <= 0.45:
        return result

    return fallback


def save_visual(vol_id: str, page_path: Path, im_orig: Image.Image,
                profile: np.ndarray, fold_x: int | None,
                boundary_left: int | None, boundary_right: int | None) -> Path:
    W, H = im_orig.size
    PROF_H = 130
    PAD = 10

    im_draw = im_orig.convert("RGB").copy()
    draw = ImageDraw.Draw(im_draw)

    # Pliegue central (azul) — solo en doble folio
    if fold_x is not None:
        draw.line([(fold_x, 0), (fold_x, H)], fill=(0, 80, 200), width=2)

    # Límite columna izquierda (verde)
    if boundary_left:
        draw.line([(boundary_left, 0), (boundary_left, H)], fill=(0, 180, 0), width=3)
        if boundary_left > 0:
            im_draw.paste(
                Image.new("RGB", (boundary_left, H), (200, 255, 200)),
                (0, 0),
                Image.new("RGBA", (boundary_left, H), (0, 200, 0, 40))
            )

    # Límite columna derecha (verde)
    if boundary_right:
        draw.line([(boundary_right, 0), (boundary_right, H)], fill=(0, 180, 0), width=3)
        zone_w = boundary_right - fold_x
        if zone_w > 0:
            im_draw.paste(
                Image.new("RGB", (zone_w, H), (200, 255, 200)),
                (fold_x, 0),
                Image.new("RGBA", (zone_w, H), (0, 200, 0, 40))
            )

    # Gráfico del perfil
    canvas = Image.new("RGB", (W, H + PROF_H + PAD * 2), (245, 245, 245))
    canvas.paste(im_draw, (0, 0))
    draw2 = ImageDraw.Draw(canvas)

    y_base = H + PAD + PROF_H
    p = profile[:W]
    p_norm = p / (p.max() + 1e-9)
    for x in range(min(W - 1, len(p) - 1)):
        y1 = y_base - int(p_norm[x]     * PROF_H)
        y2 = y_base - int(p_norm[x + 1] * PROF_H)
        draw2.line([(x, y1), (x + 1, y2)], fill=(50, 100, 200), width=1)

    for bx, color in [(fold_x if fold_x else None, (0, 80, 200)),
                      (boundary_left, (0, 180, 0)),
                      (boundary_right, (0, 180, 0))]:
        if bx:
            draw2.line([(bx, H + PAD), (bx, y_base)], fill=color, width=2)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    bl = f"izq={boundary_left}({boundary_left/W*100:.0f}%)" if boundary_left else "izq=?"
    br = f"der={boundary_right}({boundary_right/W*100:.0f}%)" if boundary_right else "der=?"
    fold_str = f"pliegue={fold_x}({fold_x/W*100:.0f}%)" if fold_x else "simple"
    label = f"{vol_id} | {page_path.name} | {fold_str} | {bl} | {br}"
    draw2.text((PAD, H + PAD + 2), label, fill=(60, 60, 60), font=font)

    out = OUTPUT_DIR / f"{vol_id}_{page_path.stem}_proj.png"
    canvas.save(out)
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(RANDOM_SEED)

    with open(TEATRO_IDS) as f:
        teatro = json.load(f)

    vols = [DATASET_DIR / v for v in teatro if (DATASET_DIR / v).is_dir()]
    random.shuffle(vols)

    pages = []
    for vol_dir in vols:
        ps = sorted(vol_dir.glob("*.png"))
        if ps:
            pages.append((vol_dir.name, random.choice(ps)))
        if len(pages) >= NUM_PAGES:
            break

    print(f"Procesando {len(pages)} páginas...\n")

    for vol_id, page_path in pages:
        im = Image.open(page_path).convert("L")
        arr = np.array(im)
        W, H = im.width, im.height
        is_double = W > H * 1.2  # doble folio si ancho > 1.2× alto
        profile = vertical_profile(arr)

        if is_double:
            fold_x = find_fold(W)
            boundary_left  = find_name_boundary(profile, 0, fold_x, W)
            boundary_right = find_name_boundary(profile, fold_x, W, W)
            tipo = "doble"
        else:
            fold_x = W // 2
            boundary_left  = find_name_boundary(profile, 0, W, W)
            boundary_right = None
            tipo = "simple"

        bl = f"x={boundary_left}({boundary_left/W*100:.1f}%)" if boundary_left else "NO"
        br = f"x={boundary_right}({boundary_right/W*100:.1f}%)" if boundary_right else "—"
        print(f"  {vol_id} | {page_path.name} [{tipo}]")
        print(f"    pliegue={fold_x}({fold_x/W*100:.1f}%) | izq={bl} | der={br}")

        out = save_visual(vol_id, page_path, im, profile, fold_x if is_double else None,
                          boundary_left, boundary_right)
        print(f"    → {out.name}\n")


if __name__ == "__main__":
    main()
