#!/usr/bin/env python3
"""
Etiquetado automático de clusters en 2 pasadas, SIN fusionar/separar (la fase 1 ya
clusterizó). Solo NOMBRA cada cluster y marca ruido.

Idea (lo que pidió el usuario):
  - La fase 1 dejó cada personaje en su(s) cluster(s); cada cluster tiene el MISMO
    nombre escrito N veces (los recortes del locutor en el margen izquierdo).
  - Pasada A (difusa, determinista): para cada cluster cruza sus lecturas TRIDIS con
    el REPARTO conocido por distancia de texto. Lo que se parece claramente a un
    nombre del reparto -> ese nombre. Lo que no se parece a nada y es 'ibid/cerv/
    número/basura' -> ruido. Lo dudoso queda 'pendiente'.
  - Pasada B (VLM, opcional): SOLO los clusters dudosos. Le enseña a Qwen los recortes
    de ESE cluster (todos el mismo nombre) + el reparto como vocabulario CERRADO y le
    pide elegir un nombre del reparto, 'ruido', o repetir la lectura cruda. Nunca
    fusiona ni inventa fuera del reparto.

Salida: imprime RENAME="..." y DROP="..." listos para relabel.py, y un resumen.
Con APPLY=1 además llama a relabel.py directamente.

Uso:
  CUDA_VISIBLE_DEVICES=0 VOL_ID=0000222212 \
  REPARTO="cleto,consuelo,pepe,pepito,manuel" python relabel_auto.py
"""
import os, re, pickle, subprocess, sys
from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

VOL_ID   = os.environ.get('VOL_ID', '0000222212')
TAG      = os.environ.get('TAG', 'tridis_a0.50_t0.30')
STR_SRC  = os.environ.get('STR_SRC', 'tridis')
OUT_BASE = os.environ.get('OUT_BASE', '/data/113-1/users/msiles/teatro_results')
OUT_DIR  = Path(OUT_BASE) / VOL_ID
REPARTO  = os.environ.get('REPARTO', '')
HI       = float(os.environ.get('HI', '0.72'))   # match difuso seguro -> nombre del reparto
LO       = float(os.environ.get('LO', '0.55'))   # por debajo -> no es ese nombre
USE_VLM  = os.environ.get('USE_VLM', '1') == '1'  # pasada B con Qwen para los dudosos
APPLY    = os.environ.get('APPLY', '0') == '1'
MODEL    = os.environ.get('QWEN_MODEL',
    '/data/151-1/users/elopez/models/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/5b5eecc7efc2c3e86839993f2689bbbdf06bd8d4')

NOISE_RE = re.compile(r'^(ibid|idem|cerv|cer|coro|fin|acto|esc(ena)?|\W*|\d+|[a-z])$')

def norm(s):
    s = (s or '').lower().strip()
    s = re.sub(r'[^a-záéíóúñ ]', '', s)
    return re.sub(r'\s+', ' ', s).strip()

def sim(a, b):
    """Similitud a-b con bonus por prefijo (abreviaturas: 'consu'->'consuelo')."""
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    r = SequenceMatcher(None, a, b).ratio()
    # prefijo: una abreviatura del nombre (>=3 chars) cuenta como match fuerte
    short, long = sorted((a, b), key=len)
    if len(short) >= 3 and long.startswith(short):
        r = max(r, 0.85)
    # match por token (nombres compuestos: 'd joaq' ~ 'don joaquin')
    for tok in b.split():
        if len(tok) >= 3 and (tok.startswith(a) or a.startswith(tok)):
            r = max(r, 0.8)
    return r

def is_noise(reading):
    n = norm(reading)
    return (not n) or bool(NOISE_RE.match(n.replace(' ', ''))) or len(n) < 2

def best_cast(strings, cast):
    """Mejor nombre del reparto para un cluster: vota entre todas las lecturas de sus recortes."""
    if not cast:
        return None, 0.0
    agg = {c: 0.0 for c in cast}
    for s in strings:
        scores = {c: sim(s, c) for c in cast}
        c = max(scores, key=scores.get)
        if scores[c] >= LO:
            agg[c] += scores[c]
    winner = max(agg, key=agg.get)
    # score normalizado = aporte medio por recorte del ganador
    score = agg[winner] / max(1, len(strings))
    # también el pico (mejor recorte suelto) para no penalizar clusters grandes con ruido
    peak = max((sim(s, winner) for s in strings), default=0.0)
    return winner, max(score, peak)

def main():
    d = pickle.load(open(OUT_DIR / f'labels_{TAG}.pkl', 'rb'))
    labels = list(d['labels']); names = {int(k): v for k, v in d['names'].items()}
    strings = pickle.load(open(OUT_DIR / f'strings_{STR_SRC}.pkl', 'rb'))

    cast = []
    seen = set()
    for c in REPARTO.split(','):
        c = norm(c)
        if c and c not in seen:
            seen.add(c); cast.append(c)

    cids = sorted(set(int(l) for l in labels if l != -1),
                  key=lambda c: -sum(1 for l in labels if l == c))
    by_cid = {c: [strings[k] for k in range(len(labels)) if labels[k] == c] for c in cids}

    rename, drop, defer = [], [], []
    decided = {}   # cid -> nombre (o None=ruido)
    for cid in cids:
        cur = names[cid]
        strs = by_cid[cid]
        cast_name, score = best_cast(strs, cast)
        # mayoría de recortes que son ruido evidente
        noise_frac = sum(is_noise(s) for s in strs) / max(1, len(strs))
        if cast_name and score >= HI:
            decided[cid] = cast_name                       # A: match seguro al reparto
        elif is_noise(cur) or noise_frac >= 0.6:
            decided[cid] = None                            # A: ruido
        else:
            defer.append(cid)                              # -> pasada B (VLM)

    # ---- Pasada B: VLM solo para los dudosos ----
    if defer and USE_VLM:
        print(f'Pasada B (VLM): {len(defer)} clusters dudosos...', file=sys.stderr)
        import torch
        from PIL import Image
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        imgs = pickle.load(open(OUT_DIR / 'feats.pkl', 'rb'))['imgs']
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=torch.float16, device_map='cuda:0', local_files_only=True)
        proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        for cid in defer:
            idx = [k for k in range(len(labels)) if labels[k] == cid][:8]
            crops = [imgs[k].convert('RGB') for k in idx]
            crops = [im.resize((max(1, int(im.width*60/im.height)), 60)) for im in crops]
            vocab = ', '.join(cast) if cast else '(sin reparto)'
            prompt = (
                "Todos estos recortes manuscritos son el MISMO nombre de personaje, escrito varias veces "
                "en el margen de una obra de teatro. Léelo. "
                f"Personajes de la obra: {vocab}. "
                "Responde UNA sola palabra: el nombre del personaje de esa lista que corresponde; "
                "o 'ruido' si NO es un nombre (ibid, cerv, acotación, número, basura); "
                "o, si es claramente un nombre que NO está en la lista, escríbelo. NO inventes."
            )
            content = [{'type': 'image', 'image': im} for im in crops]
            content.append({'type': 'text', 'text': prompt})
            msgs = [{'role': 'user', 'content': content}]
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ins = proc(text=[txt], images=crops, return_tensors='pt').to('cuda:0')
            with torch.no_grad():
                out = model.generate(**ins, max_new_tokens=20, do_sample=False)
            ans = norm(proc.decode(out[0][ins['input_ids'].shape[1]:], skip_special_tokens=True))
            ans = ans.split('\n')[0].strip()
            if ans in ('ruido', 'noise', '') or is_noise(ans):
                decided[cid] = None
            else:
                # si el VLM dice un nombre casi-igual a uno del reparto, normaliza a ese
                if cast:
                    cn, sc = max(((c, sim(ans, c)) for c in cast), key=lambda x: x[1])
                    ans = cn if sc >= HI else ans
                decided[cid] = ans
    else:
        for cid in defer:
            decided[cid] = names[cid]   # sin VLM: deja la lectura cruda (revisión manual)

    # ---- construir RENAME/DROP ----
    for cid in cids:
        nm = decided.get(cid, names[cid])
        cur = names[cid]
        if nm is None:
            drop.append(cur)
        elif norm(nm) != norm(cur):
            rename.append(f'{cur}:{nm}')

    # resumen legible
    print('\n===== DECISIÓN POR CLUSTER =====')
    for cid in cids:
        nm = decided.get(cid, names[cid])
        tag = 'RUIDO' if nm is None else (nm if norm(nm) != norm(names[cid]) else '(=)')
        via = 'B/vlm' if cid in defer else 'A/fuzzy'
        print(f'  {sum(1 for l in labels if l==cid):4d}  «{names[cid]}»  -> {tag:20s} [{via}]')
    print('\n===== RENAME/DROP =====')
    rn = ';'.join(rename); dp = ';'.join(drop)
    print(f'RENAME="{rn}"')
    print(f'DROP="{dp}"')

    if APPLY:
        env = dict(os.environ, VOL_ID=VOL_ID, TAG=TAG, OUT_BASE=OUT_BASE, RENAME=rn, DROP=dp)
        subprocess.run([sys.executable, str(Path(__file__).parent / 'relabel.py')], env=env, check=True)

if __name__ == '__main__':
    main()