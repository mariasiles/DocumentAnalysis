#!/usr/bin/env python3
"""
Extrae nombres de personajes de manuscritos teatrales usando un VLM local (vLLM).

Para cada volumen en teatro_ids.json procesa todas sus páginas y guarda
un JSON con los personajes por página y el reparto completo del volumen.

Requisito: vLLM corriendo en localhost con un modelo multimodal, p.ej.:
  CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2-VL-7B-Instruct \\
    --max-model-len 8192 --port 7000 --gpu_memory_utilization 0.8

Uso:
  python extract_characters.py
  python extract_characters.py --port 7000 --model Qwen/Qwen2-VL-7B-Instruct
  python extract_characters.py --max-pages 10   # solo primeras N páginas por volumen
"""

import json
import base64
import argparse
import re
from pathlib import Path
from openai import OpenAI

DATASET_DIR = Path('/data/123-1/datasets/AnyScript/binarized')
CATALOG     = Path('/data/123-1/datasets/AnyScript/full_catalog_data.json')
TEATRO_IDS  = Path('/data/113-1/users/msiles/teatro_ids.json')
OUTPUT_DIR  = Path('/data/113-1/users/msiles/characters')

PROMPT = """\
Título: {title}
Fecha: {date}
{desc}

Esta es una página de un manuscrito teatral español.
Identifica los personajes principales hablantes fijándote en estos patrones visuales:
- Son palabras cortas (1-3 palabras) que aparecen repetidas a lo largo de la página
- Están alineadas al margen izquierdo de cada columna de texto
- Siempre van seguidas del texto del diálogo (en la misma línea o la siguiente)
- Se escriben de forma consistente y destacada respecto al resto del texto
- No son frases largas ni descripciones de acción

No incluyas acotaciones escénicas ni títulos de acto o escena.
Devuelve SOLO una lista JSON de nombres únicos, ejemplo: ["Juana", "Pepito", "El Doctor"]
Si no hay personajes hablantes visibles en esta página devuelve: []
"""


def encode_image(path: Path) -> str:
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


NOISE_NAMES = {'Pepito', 'El Doctor', 'El Picaro', 'La Correspondencia Autógrafa'}

def parse_names(text: str) -> list[str]:
    # eliminar bloques markdown ```...```
    text = re.sub(r'```[a-zA-Z]*', '', text).strip()
    # buscar lista JSON — greedy para coger listas multilínea
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        try:
            names = json.loads(match.group())
            return [n.strip().strip('"').strip("'").rstrip(',')
                    for n in names
                    if isinstance(n, str) and n.strip()
                    and n.strip() not in NOISE_NAMES
                    and len(n.strip()) < 50
                    and n.strip() not in ('[', ']', '')]
        except Exception:
            pass
    # fallback: líneas cortas que parezcan nombres
    names = []
    for line in text.splitlines():
        line = line.strip().lstrip('-•*123456789.').strip().strip('"').rstrip(',')
        if line and len(line) < 50 and line not in NOISE_NAMES and line not in ('[', ']'):
            names.append(line)
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',      type=int, default=7000)
    parser.add_argument('--model',     default='Qwen/Qwen2-VL-7B-Instruct')
    parser.add_argument('--max-pages',    type=int, default=None,
                        help='Máximo de páginas por volumen (None = todas)')
    parser.add_argument('--max-volumes',  type=int, default=None,
                        help='Máximo de volúmenes a procesar (None = todos)')
    parser.add_argument('--vol-ids-file', type=str, default=None,
                        help='Fichero con una lista de vol_ids a procesar (uno por línea)')
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url=f'http://localhost:{args.port}/v1', api_key='dummy')

    with open(CATALOG) as f:
        catalog = json.load(f)

    if args.vol_ids_file:
        ids = [line.strip() for line in open(args.vol_ids_file) if line.strip()]
        ids = [vid for vid in ids if (DATASET_DIR / vid).is_dir()]
    else:
        ids = sorted(
            vid for vid, meta in catalog.items()
            if any('Teatro' in c for c in meta.get('categories', []))
            and (DATASET_DIR / vid).is_dir()
        )
    if args.max_volumes:
        ids = ids[:args.max_volumes]
    print(f"Volúmenes a procesar: {len(ids)}")

    for i, vol_id in enumerate(ids):
        out_file = OUTPUT_DIR / f'{vol_id}.json'
        if out_file.exists():
            print(f"[{i+1}/{len(ids)}] {vol_id} — ya procesado, skip")
            continue

        vol_dir = DATASET_DIR / vol_id
        if not vol_dir.is_dir():
            print(f"[{i+1}/{len(ids)}] {vol_id} — directorio no encontrado, skip")
            continue

        # Metadatos del catálogo
        meta  = catalog.get(vol_id, {})
        title = meta.get('title', 'Desconocido')
        date  = ', '.join(meta.get('date', []))
        desc  = re.sub(r'<[^>]+>', '', meta.get('desc', ''))

        prompt = PROMPT.format(title=title, date=date, desc=desc)

        pages = sorted(vol_dir.glob('*.png'))
        if args.max_pages:
            pages = pages[:args.max_pages]

        print(f"[{i+1}/{len(ids)}] {vol_id} | {len(pages)} páginas | {title[:70]}")

        result = {
            'vol_id':     vol_id,
            'title':      title,
            'date':       date,
            'pages':      {},
            'personajes': [],
        }
        all_names: set[str] = set()

        for page_path in pages:
            try:
                b64  = encode_image(page_path)
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=[{
                        'role': 'user',
                        'content': [
                            {'type': 'text',      'text': prompt},
                            {'type': 'image_url', 'image_url': {
                                'url': f'data:image/png;base64,{b64}'
                            }},
                        ],
                    }],
                    max_tokens=256,
                    temperature=0.1,
                )
                text  = resp.choices[0].message.content
                names = parse_names(text)
                result['pages'][page_path.name] = names
                all_names.update(names)
                print(f"  {page_path.name}: {names}")

            except Exception as e:
                print(f"  ERROR {page_path.name}: {e}")
                result['pages'][page_path.name] = []

        result['personajes'] = sorted(all_names)
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"  → {out_file.name} | {len(all_names)} personajes únicos: {sorted(all_names)}\n")


if __name__ == '__main__':
    main()
