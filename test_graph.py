#!/usr/bin/env python3
"""
Grafo de personajes de una obra.
  - Nodos  = personajes (un color cada uno), tamaño ∝ nº de apariciones
  - Aristas = co-ocurrencia SECUENCIAL: cuántas veces un personaje habla
              justo después de otro (en orden de lectura del volumen)

Entrada : labels_*.pkl (generado por test_clustering_hybrid.py)
Salida  : graph_*.png  +  graph_*.json (nodos y aristas)
"""
import os, pickle, json, colorsys, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VOL_ID = os.environ.get('VOL_ID', '0000099771')
TAG    = os.environ.get('TAG', 'tridis_a0.50_t0.30')
OUT_BASE = os.environ.get('OUT_BASE', '/home/msiles/project/test_clusters')
OUT_DIR = Path(OUT_BASE) / VOL_ID
MIN_EDGE = int(os.environ.get('MIN_EDGE', '1'))   # peso mínimo de arista para dibujarla

def load():
    d = pickle.load(open(OUT_DIR / f'labels_{TAG}.pkl', 'rb'))
    return d['labels'], d['pages'], d['names']

def build_edges(labels):
    """Secuencia de hablantes en orden; arista entre turnos consecutivos distintos."""
    seq = [int(l) for l in labels if l != -1]
    # colapsar repeticiones (un personaje con varias líneas seguidas = un turno)
    collapsed = []
    for c in seq:
        if not collapsed or collapsed[-1] != c:
            collapsed.append(c)
    edges = Counter()
    for a, b in zip(collapsed, collapsed[1:]):
        edges[tuple(sorted((a, b)))] += 1
    return edges

def palette(n):
    cols = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.65, 0.95)
        cols.append((int(r*255), int(g*255), int(b*255)))
    return cols

def draw(names, counts, edges, path):
    G = nx.Graph()
    for cid in names:
        G.add_node(cid)
    for (a, b), w in edges.items():
        if w >= MIN_EDGE:
            G.add_edge(a, b, weight=w)
    try:
        pos = nx.spring_layout(G, weight='weight', seed=42, k=1.2)
    except Exception:
        pos = nx.circular_layout(G)

    ids = list(names.keys())
    cols = {cid: tuple(c/255 for c in col) for cid, col in zip(ids, palette(len(ids)))}
    cmax = max(counts.values())
    wmax = max([w for w in edges.values()] + [1])

    fig, ax = plt.subplots(figsize=(15, 11))
    # aristas: grosor ∝ peso
    for (a, b), w in edges.items():
        if w < MIN_EDGE: continue
        nx.draw_networkx_edges(G, pos, edgelist=[(a, b)], ax=ax,
                               width=0.5 + 6 * w / wmax, edge_color='#999999', alpha=0.6)
    # etiquetas de peso en las aristas
    elabels = {(a, b): w for (a, b), w in edges.items() if w >= MIN_EDGE}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=elabels, ax=ax,
                                 font_size=9, font_color='#555555')
    # nodos: tamaño ∝ apariciones, color por personaje
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=ids,
                           node_size=[800 + 4000 * counts[c] / cmax for c in ids],
                           node_color=[cols[c] for c in ids],
                           edgecolors='#333333', linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            labels={c: f"{names[c]}\n({counts[c]})" for c in ids},
                            font_size=11, font_weight='bold')
    ax.set_title(f'Grafo de personajes — {VOL_ID}', fontsize=15)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f'  → {path}')

def main():
    labels, pages, names = load()
    names = {int(k): v for k, v in names.items()}
    counts = {cid: int((np.array(labels) == cid).sum()) for cid in names}
    edges = build_edges(labels)

    print(f'Volumen {VOL_ID} | {len(names)} personajes | {len(edges)} aristas')
    print('Aristas (quién habla tras quién):')
    for (a, b), w in sorted(edges.items(), key=lambda kv: -kv[1]):
        print(f'  {names[a]:10s} — {names[b]:10s}  {w}')

    out_png = OUT_DIR / f'graph_{TAG}.png'
    draw(names, counts, edges, out_png)
    # espejo: copia el grafo también a test_clusters/{VOL_ID}/  (NO_PROJECT=1 lo desactiva)
    mirror = Path('/home/msiles/project/test_clusters') / VOL_ID
    if os.environ.get('NO_PROJECT') != '1' and mirror.resolve() != OUT_DIR.resolve():
        mirror.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(out_png, mirror / out_png.name)
        print(f'  → (espejo) {mirror / out_png.name}')
    # export JSON
    gj = {'nodes': [{'id': cid, 'name': names[cid], 'count': counts[cid]} for cid in names],
          'edges': [{'a': names[a], 'b': names[b], 'weight': w} for (a, b), w in edges.items()]}
    jpath = OUT_DIR / f'graph_{TAG}.json'
    json.dump(gj, open(jpath, 'w'), ensure_ascii=False, indent=2)
    print(f'  → {jpath}')

if __name__ == '__main__':
    main()