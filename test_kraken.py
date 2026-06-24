"""
Test kraken HTR sobre páginas del dataset AnyScript (solo manuscritos de teatro).

Uso:
    python test_kraken.py

Requisitos:
    pip install kraken Pillow

Modelos usados (se descargan automáticamente):
    - TRIDIS v2  → manuscritos medievales y modernos tempranos s.XI-XVI
                   (latín, español antiguo, francés antiguo)
                   DOI: 10.5281/zenodo.13862096

    - CATMuS Medieval → manuscritos a mano s.IX-XIX incl. cartas españolas s.XIX
                        DOI: 10.5281/zenodo.10066219

    - CATMuS Print Large → documentos IMPRESOS s.XVI-XXI — NO apto para manuscritos
                           DOI: 10.5281/zenodo.10592716

Salidas:
    kraken_results.txt          → transcripciones en texto plano
    samples_kraken/             → imágenes con líneas detectadas y transcripciones
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random

os.environ["HF_HOME"] = "/home/msiles/project/models"

import torch
torch.backends.cudnn.enabled = False

# ----------------------------------------------------------------
# CONFIGURACIÓN
# ----------------------------------------------------------------
DATASET_DIR    = Path("/data/123-1/datasets/AnyScript/original")
TEATRO_IDS     = Path("/data/113-1/users/msiles/teatro_ids.json")
OUTPUT_FILE    = Path("/home/msiles/project/kraken_results.txt")
COORDS_FILE    = Path("/home/msiles/project/kraken_coords.tsv")
SAMPLES_DIR    = Path("/home/msiles/project/samples_kraken")
MODELS_DIR     = Path("/home/msiles/project/models_kraken")

NUM_PAGES      = 10     # total de páginas a procesar
RANDOM_SEED    = 42     # para reproducibilidad
DEVICE         = "cuda:0"

MODELS = {
    "catmus_medieval": {
        "url":  "https://zenodo.org/api/records/10066219/files/CATMUS%20Medieval%201.0.0.mlmodel/content",
        "file": "CATMUS_Medieval_1.0.0.mlmodel",
        "desc": "Manuscritos a mano s.IX-XIX incl. cartas españolas s.XIX (RECOMENDADO)"
    },
    "tridis_v2": {
        "url":  "https://zenodo.org/api/records/13862096/files/Tridis_v2_Medieval_EarlyModern.mlmodel/content",
        "file": "TRIDIS_v2.mlmodel",
        "desc": "Manuscritos a mano s.XI-XVI (latín, español antiguo)"
    },
    "catmus_print": {
        "url":  "https://zenodo.org/api/records/10592716/files/catmus-print-fondue-large.mlmodel/content",
        "file": "catmus-print-fondue-large.mlmodel",
        "desc": "Documentos IMPRESOS s.XVI-XXI — NO apto para manuscritos"
    },
}
MODEL_TO_USE = "tridis_v2"
# ----------------------------------------------------------------


def check_dependencies():
    missing = []
    try:
        import kraken
    except ImportError:
        missing.append("kraken")
    try:
        from PIL import Image
    except ImportError:
        missing.append("Pillow")
    if missing:
        print("Faltan dependencias. Instálalas con:")
        print(f"  pip install {' '.join(missing)}")
        sys.exit(1)


def download_model(model_key: str) -> Path:
    cfg = MODELS[model_key]
    model_path = MODELS_DIR / cfg["file"]

    if model_path.exists():
        print(f"Modelo ya descargado: {model_path}")
        return model_path

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Descargando modelo '{model_key}'...")
    print(f"  URL: {cfg['url']}")

    result = subprocess.run(
        ["wget", "-q", "--show-progress", cfg["url"], "-O", str(model_path)],
        capture_output=False
    )

    if result.returncode != 0 or not model_path.exists() or model_path.stat().st_size == 0:
        print("ERROR descargando modelo")
        model_path.unlink(missing_ok=True)
        sys.exit(1)

    print(f"Modelo guardado en: {model_path}\n")
    return model_path


def get_sample_pages(n_pages: int) -> list:
    """Selecciona n_pages páginas aleatorias de volúmenes de teatro."""
    random.seed(RANDOM_SEED)

    with open(TEATRO_IDS, encoding="utf-8") as f:
        teatro = json.load(f)

    available_vols = [
        DATASET_DIR / vol_id
        for vol_id in teatro
        if (DATASET_DIR / vol_id).is_dir()
    ]

    pages = []
    random.shuffle(available_vols)
    for vol_dir in available_vols:
        vol_pages = sorted(vol_dir.glob("*.png"))
        if vol_pages:
            pages.append((vol_dir.name, random.choice(vol_pages)))
        if len(pages) >= n_pages:
            break

    return pages


def transcribe_page(model, im: Image.Image) -> tuple:
    from kraken import blla, rpred

    seg = blla.segment(im, device=DEVICE)
    lines_data = []
    pred_it = rpred.rpred(model, im, seg)
    for i, record in enumerate(pred_it):
        text = record.prediction.strip()
        line = seg.lines[i] if i < len(seg.lines) else None
        x_start = line.baseline[0][0] if (line and line.baseline) else None
        x_end   = line.baseline[-1][0] if (line and line.baseline) else None
        y_start = min(p[1] for p in line.baseline) if (line and line.baseline) else None
        y_end   = max(p[1] for p in line.baseline) if (line and line.baseline) else None
        # posición del último carácter de la primera palabra
        first_word = text.split()[0] if text.split() else ""
        x_word_end = None
        if first_word and hasattr(record, 'cuts') and record.cuts:
            try:
                n = len(first_word)
                right_cut = record.cuts[n]  # borde derecho del último carácter
                x_word_end = int(max(pt[0] for pt in right_cut))
            except Exception:
                x_word_end = None
        lines_data.append({
            "text":      text,
            "x_start":   x_start,
            "x_end":     x_end,
            "y_start":   y_start,
            "y_end":     y_end,
            "x_word_end": x_word_end,
        })

    lines_text = [l["text"] for l in lines_data if l["text"]]
    return lines_text, seg, lines_data


def save_visual(vol_id: str, page_name: str, im: Image.Image,
                seg, lines_text: list) -> Path:
    PADDING   = 15
    TEXT_W    = 550
    TEXT_SIZE = 16
    BG_COLOR  = (255, 255, 255)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", TEXT_SIZE)
    except Exception:
        font = ImageFont.load_default()

    max_w = 700
    ratio = min(1.0, max_w / im.width)
    new_size = (int(im.width * ratio), int(im.height * ratio))
    im_resized = im.resize(new_size, Image.LANCZOS).convert("RGB")

    draw = ImageDraw.Draw(im_resized)
    if hasattr(seg, 'lines'):
        for line in seg.lines:
            if hasattr(line, 'baseline') and line.baseline:
                pts = [(int(x * ratio), int(y * ratio)) for x, y in line.baseline]
                if len(pts) >= 2:
                    draw.line(pts, fill=(255, 0, 0), width=2)

    text_h = max(im_resized.height, len(lines_text) * (TEXT_SIZE + 6) + PADDING * 2)
    total_w = im_resized.width + TEXT_W + PADDING * 3
    total_h = max(im_resized.height, text_h)

    canvas = Image.new("RGB", (total_w, total_h), BG_COLOR)
    canvas.paste(im_resized, (0, 0))

    draw2 = ImageDraw.Draw(canvas)
    x_text = im_resized.width + PADDING * 2
    y = PADDING

    draw2.text((x_text, y), f"Vol: {vol_id} | {page_name}", fill=(100, 100, 100), font=font)
    y += TEXT_SIZE + 10
    draw2.line([(x_text, y), (total_w - PADDING, y)], fill=(200, 200, 200), width=1)
    y += 8

    for i, text in enumerate(lines_text):
        draw2.text((x_text, y), f"{i+1:02d}. {text}", fill=(20, 20, 20), font=font)
        y += TEXT_SIZE + 5
        if y > total_h - TEXT_SIZE:
            break

    out_path = SAMPLES_DIR / f"{vol_id}_{page_name.replace('.png', '')}_visual.png"
    canvas.save(out_path)
    return out_path


def main():
    check_dependencies()

    if not DATASET_DIR.exists():
        print(f"ERROR: No se encuentra el dataset en {DATASET_DIR}")
        sys.exit(1)

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    model_path = download_model(MODEL_TO_USE)

    from kraken.lib import models as kraken_models
    print(f"Cargando modelo: {model_path.name}...")
    model = kraken_models.load_any(str(model_path), device=DEVICE)
    print("Modelo cargado.\n")

    sample_pages = get_sample_pages(NUM_PAGES)
    print(f"Procesando {len(sample_pages)} páginas de teatro...\n")

    results = []

    for vol_id, page_path in sample_pages:
        print(f"{'='*60}")
        print(f"Volumen : {vol_id}")
        print(f"Página  : {page_path.name}")
        print(f"{'='*60}")

        try:
            im = Image.open(page_path).convert("RGB")
            lines_text, seg, lines_data = transcribe_page(model, im)

            for i, text in enumerate(lines_text):
                print(f"  Línea {i+1:02d}: {text}")

            visual_path = save_visual(vol_id, page_path.name, im, seg, lines_text)
            print(f"  Visual: {visual_path}\n")

            results.append({
                "volume":   vol_id,
                "page":     page_path.name,
                "lines":    lines_text,
                "visual":   str(visual_path),
                "lines_data": lines_data,
            })

        except Exception as e:
            print(f"  ERROR: {e}\n")
            results.append({
                "volume":     vol_id,
                "page":       page_path.name,
                "lines":      [f"ERROR: {e}"],
                "visual":     "",
                "lines_data": []
            })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        cfg = MODELS[MODEL_TO_USE]
        f.write("RESULTADOS kraken HTR — AnyScript Dataset\n")
        f.write(f"Modelo : {cfg['file']}\n")
        f.write(f"Desc   : {cfg['desc']}\n")
        f.write(f"Páginas: {len(results)}\n")
        f.write("=" * 60 + "\n\n")

        for r in results:
            f.write(f"VOLUMEN: {r['volume']}\n")
            f.write(f"PÁGINA : {r['page']}\n")
            f.write(f"VISUAL : {r['visual']}\n")
            f.write("-" * 40 + "\n")
            f.write("\n".join(r["lines"]) + "\n\n")

    import csv
    with open(COORDS_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["volume", "page", "line_idx", "x_start", "x_end", "y_start", "y_end", "x_word_end", "text"])
        for r in results:
            for idx, ld in enumerate(r["lines_data"]):
                writer.writerow([r["volume"], r["page"], idx,
                                 ld["x_start"], ld["x_end"],
                                 ld["y_start"], ld["y_end"],
                                 ld["x_word_end"], ld["text"]])

    print(f"\nResultados guardados en : {OUTPUT_FILE}")
    print(f"Coordenadas en         : {COORDS_FILE}")
    print(f"Imágenes en            : {SAMPLES_DIR}/")


if __name__ == "__main__":
    main()
