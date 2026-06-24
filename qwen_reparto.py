#!/usr/bin/env python3
"""
Descubre el reparto de un volumen con Qwen2.5-VL (sin vLLM, vía transformers).

Le pasa a Qwen:
  1. La rejilla del primer cluster visual (clusters_encoder_*.png) → recortes de
     nombres agrupados por parecido (aunque la transcripción los lea mal).
  2. Unas páginas aleatorias del diálogo → contexto: los nombres van en el margen
     izquierdo.
Y le pide la lista de personajes distintos. Sustituye el paso manual de mirar la
rejilla y dictar el reparto.

Uso:
  CUDA_VISIBLE_DEVICES=0 VOL_ID=0000224639 python qwen_reparto.py
"""
import os, sys, glob, random
from pathlib import Path
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

VOL_ID   = os.environ.get('VOL_ID', '0000224639')
OUT_BASE = os.environ.get('OUT_BASE', '/data/113-1/users/msiles/teatro_results')
ORIG_DIR = Path(f'/data/123-1/datasets/AnyScript/original/{VOL_ID}')
NPAGES   = int(os.environ.get('NPAGES', '6'))
MODEL    = os.environ.get('QWEN_MODEL',
    '/data/151-1/users/elopez/models/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/5b5eecc7efc2c3e86839993f2689bbbdf06bd8d4')

# localizar la rejilla de clusters (data o espejo en project)
cand = [Path(OUT_BASE)/VOL_ID/'clusters_encoder_thresh0.30.png',
        Path('/home/msiles/project/test_clusters')/VOL_ID/'clusters_encoder_thresh0.30.png']
CLUSTER_IMG = next((p for p in cand if p.exists()), None)

PROMPT = (
    "Estas imágenes son de un manuscrito de una obra de teatro española. "
    "La PRIMERA imagen es una rejilla de recortes de NOMBRES DE PERSONAJE (los locutores), "
    "agrupados por parecido visual: cada grupo/fila corresponde a un personaje, aunque la letra sea difícil. "
    "Las DEMÁS imágenes son páginas del diálogo, donde los nombres de los personajes aparecen escritos en el "
    "MARGEN IZQUIERDO (a veces abreviados). "
    "Lee con atención y dime ÚNICAMENTE la lista de nombres de personaje DISTINTOS que reconoces "
    "(sin repetir, sin incluir 'Acto', 'Escena', acotaciones ni números). "
    "Responde solo con la lista separada por comas, en minúsculas."
)

def rs(im, maxside=1280):
    w, h = im.size
    r = min(maxside / max(w, h), 1.0)
    return im.resize((max(1, int(w*r)), max(1, int(h*r))))

def main():
    print(f'Cargando Qwen2.5-VL...')
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map='cuda:0', local_files_only=True)
    # cap de tokens visuales por imagen (evita OOM con grids/páginas grandes)
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True,
                                         max_pixels=int(os.environ.get('MAX_PIXELS', 1003520)))

    imgs = []
    if CLUSTER_IMG:
        imgs.append(rs(Image.open(CLUSTER_IMG).convert('RGB'), 1100))
        print(f'  rejilla: {CLUSTER_IMG}')
    pages = [p for p in glob.glob(str(ORIG_DIR/'*.png'))
             if int(p.split('_')[-1].split('.')[0]) >= 3]
    random.seed(0)
    for p in random.sample(pages, min(NPAGES, len(pages))):
        imgs.append(rs(Image.open(p).convert('RGB')))
    print(f'  {len(imgs)} imágenes a Qwen ({NPAGES} páginas + rejilla)')

    content = [{'type': 'image', 'image': im} for im in imgs]
    content.append({'type': 'text', 'text': PROMPT})
    messages = [{'role': 'user', 'content': content}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=imgs, return_tensors='pt').to('cuda:0')
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
    gen = out[0][inputs['input_ids'].shape[1]:]
    ans = proc.decode(gen, skip_special_tokens=True).strip()
    print('\n===== REPARTO PROPUESTO POR QWEN =====')
    print(ans)

if __name__ == '__main__':
    main()