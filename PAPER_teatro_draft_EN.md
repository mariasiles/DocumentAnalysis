# Retrieval of Handwritten Theatre Books by Their Cast of Characters

**Working draft — prose, tables, and figure placement (2026-07-21)**

> Usage note. This document is the reference text for assembling the paper. Every block marked
> `[FIGURE — file.png]` states which figure (from `graficos/`) belongs at that point and what it
> should convey. Tables carry the real numbers (from `results/`). All figures live in
> `/home/msiles/project/graficos/`.

---

## Abstract

We address the problem of **retrieving handwritten theatre books** from the nineteenth century
(Spanish National Library; AnyScript / Biblioteca Digital Hispánica collection) using the **names of
their cast of characters**. Given one or more pages of an unidentified book (the *query*), the system
determines which book in a training gallery it belongs to by comparing a single **512-dimensional
descriptor** that summarises the *character graph* of the query against the descriptor of every
gallery book under cosine similarity. Retrieval is performed at the **book level** — the goal is to
name the book, not to align individual pages. The core of the method is a **graph encoder with
attention pooling** that operates on a graph whose nodes are the play's characters (detected by an
OCR feature extractor followed by clustering) and whose edges encode page-level co-occurrence,
producing a compact fingerprint of the cast. On a gallery of 974 books we reach **87.2 % Book Top-1**
and **71.6 % Page Top-1**. A control experiment shows that the model identifies books by the
**content of the character names** rather than by handwriting style: when the names are replaced with
ordinary dialogue words, performance collapses to chance (~0.2 %). The method is therefore not writer
identification but **cast-based book identification**.

---

## 1. Introduction

Large collections of handwritten theatre from the eighteenth to twentieth centuries survive today in
digitised libraries, but they are unevenly catalogued: individual pages are frequently detached from
the book they belong to. Restoring that link by hand does not scale, which motivates recovering it
automatically from the page images alone.

Most methods that read such manuscripts work from the **handwriting itself** — the shape of the strokes
— whether to transcribe the text or to identify the writer. We take a different route. Theatre carries
a simple but strong regularity: its **cast**. The same characters recur throughout a play, heading each
spoken turn, so two copies of the same work share essentially the same set of names while different
works do not. Rather than the trace, we exploit *who is on the page*.

Concretely, each page is turned into a small **character graph** — its characters are the nodes, their
page-level co-occurrences the edges — which an **attention-pooling** encoder compresses into a single
**512-dimensional descriptor**. A query page is then matched to the training book whose descriptor is
closest under cosine similarity, with book-level deduplication. The task is neither transcription nor
writer identification, but **naming the book through its cast**. A control in which the character names
are replaced by ordinary dialogue words collapses to chance, confirming that identification is
**content-based** and not a disguised form of writer recognition. On a collection of **974 books** the
method names the correct book for **87.2 %** of queries. Our contributions are:

1. A pipeline that turns a manuscript page into a **character graph** and encodes that graph into a
   512-d descriptor via attention pooling.
2. Evidence that identification rests on the **content of the names** rather than on handwriting: a
   control experiment that substitutes dialogue words for character names collapses to chance.
3. An ablation showing that **page-graphs** are the single ingredient responsible for the performance
   jump.

[FIGURE — QUERY (1).png] *Teaser (Fig. 1).* A single query page → detected name crops → character
graph → retrieved book. Optionally rebuild a cleaner teaser from the live demo.

---

## 2. Related work (brief)

Our setting sits at the intersection of handwritten document retrieval, keyword/word-spotting, and
graph-based representation learning. Unlike writer identification — which keys on the *style* of the
strokes — we deliberately key on the *content* of a structured, repeating vocabulary (the cast). Unlike
page-level word spotting, our unit of decision is the **book**, and the query representation is a
**graph of entities** (characters) rather than a bag of words. Section 5.3 makes the distinction from
writer identification explicit and empirical.

---

## 3. Data

We work on the **handwritten theatre** subset of AnyScript (the ICDAR 2026 competition corpus, built on
the Biblioteca Digital Hispánica). Global statistics of the full corpus: 1,019 unique authors, 2,298
catalogued volumes, temporal span 1350–1947; the theatre subset comprises 1,155 volumes. (Source:
`results/anyscript_analysis.txt`.)

For our experiments we use a **training gallery of 974 books** (volumes). Each book decomposes into
"booklets" (the sub-units that become page-graphs):

- Number of books (volumes): **974**
- Total number of booklets: **6,088**
- Mean: **6.25 booklets/book** (median 5, max 26)

(Source: `results/stats_libritos_por_libro.txt`.)

**Train/test split.** The test set is defined as the pages `uniq[5::10]` — one page in every ten,
starting at offset 5. The offset of 5 skips the opening pages of each volume (title page and the
*dramatis personae* page), which would otherwise leak the answer by listing every character verbatim.

[FIGURE — dataset_stats.png] Corpus statistics (pages/book, cast size/book, edges, booklets,
page-graphs). Place here, illustrating the data section.

[FIGURE — split_scheme.png] The `uniq[5::10]` split; explain that the offset of 5 avoids the
title/cast pages. Place directly below, alongside the split description.

---

## 4. Method

### 4.1 From page to character graph

The pipeline (shown in the figure in its *clustered* variant, which is the most didactic) proceeds as
follows:

1. **Page.** A binarised manuscript page.
2. **Crops.** The character-name crops (the headers that introduce each spoken turn).
3. **ViTSTR features.** A frozen ViT encoder (DeiT ViT-small, patch 16) maps each crop to a
   **19,200-d** representation (25 tokens × 768). We take the **penultimate layer**, which encodes
   letter/content information, and bypass the text head. ViTSTR is used purely as a frozen feature
   extractor, not as a full OCR system.
4. **Agglomerative clustering.** Crops are clustered using the ViTSTR features together with the TRIDIS
   transcription, under the distance `D = α · cos(features) + (1 − α) · edit(name)` with **α = 0.5**.
   Each cluster is one **character** — one graph node, represented by its centroid.
5. **Graph.** Nodes are characters; edges encode **co-occurrence** (two characters appearing on the
   same page).
6. **Graph encoder.** A graph encoder with **attention pooling** (no node-to-node self-attention — the
   graph is treated as a star) produces the **512-d** descriptor.

Retrieval then ranks gallery books by the cosine similarity of the query descriptor, with per-book
deduplication.

[FIGURE — pipielinefull.png] *Main method figure.* The full page → graph → 512-d pipeline. This is the
central figure of the method section (already laid out in Canva).

*Representation conventions for the figures (as agreed):* the **19,200-d** vector is **per crop**
(25 × 768); depict it as a labelled flat 2-D matrix, or as a 3-D cube **without** axis dimensions (an
icon) — never as a 3-D block *and* dimensions at once. The figure uses the **clustered** variant; the
retrieval procedure (train = build the gallery / test = query → cosine) is explained in the text rather
than drawn separately, and the shared chain is drawn only once.

### 4.2 Architecture

- **ViTSTR.** An encoder-only ViT (DeiT ViT-small, 16×16 patches), used **frozen**. A forward hook
  captures the 25 penultimate-layer tokens before the text head, yielding the 19,200-d per-crop
  descriptor. (Architecture in `ODAOCR/vitstr.py`; feature extraction in `test_clustering.py`,
  function `get_features`.)
- **Graph encoder (attention pooling).** Each node is projected, softmax attention weights are
  computed, and a weighted sum yields a single normalised 512-d vector. There is no self-attention
  between nodes (star topology). (Code: `train_encoder_ap.py`, `SIMPLE_encoder_ap.py`; the
  cluster-free variant is in `train_and_save_nocluster.py`.)

### 4.3 Retrieval protocol

*Training* builds the gallery: one 512-d vector per booklet/page-graph of each book. *Testing* encodes
each query into a 512-d vector and ranks books by cosine similarity, keeping the per-book maximum
(deduplication). We report **Top-1** and **P@10n** at both the **Book** (group) and **Page** levels.

[FIGURE — retrieval_A4.png] Schematic of the retrieval step (query 512-d ↔ gallery 512-d, cosine,
per-book dedup). Place at the end of the method section, illustrating §4.3.

---

## 5. Experiments

Unless stated otherwise, models use DIM = 512 and seed 0. Evaluation covers 959 groups (Book) and 2,900
pages (Page). Our full configuration is *attention pooling + hard negatives + page-graphs*.

### 5.1 Ablation

Table 1 ablates the components (base MAXP = 6). The decisive ingredient is **page-graphs**: adding them
lifts Book Top-1 from 56.5 % to 84.0 %.

**Table 1 — Ablation (Top-1 / P@10n, %).** Source: `results/ablation_results.txt`.

| Variant                                | Book Top-1 | Book P@10n | Page Top-1 | Page P@10n |
|----------------------------------------|:----------:|:----------:|:----------:|:----------:|
| Node-to-node (no training)             |    71.1    |    70.7    |    66.8    |    65.3    |
| Encoder + AP                           |    62.9    |    64.4    |    39.1    |    40.5    |
| Encoder + AP + hard negatives          |    56.5    |    58.0    |    38.2    |    39.1    |
| Encoder + AP + page-graphs             |    83.0    |    84.7    |    63.4    |    64.1    |
| Encoder + AP + hard-neg + page-graphs  |  **84.0**  |  **85.4**  |  **64.2**  |  **65.3**  |

[FIGURE — ablation_bars.png] The same figures as a bar chart, beside Table 1. (`tabla_ablation.png`
provides a booktabs image alternative.)

### 5.2 Number of page-graphs per volume (MAXP)

Table 2 sweeps MAXP, the number of page-graphs retained per volume, under the full configuration. The
**sweet spot is MAXP = 30** (Book Top-1 87.2 %, Page Top-1 71.6 %).

**Table 2 — MAXP sweep (Top-1 / P@10n, %).** Source: `results/maxp_sweep.txt`.

| MAXP   | Book Top-1 | Book P@10n | Page Top-1 | Page P@10n |
|--------|:----------:|:----------:|:----------:|:----------:|
| 6      |    84.0    |    85.4    |    64.2    |    65.3    |
| 10     |    85.9    |    86.3    |    68.0    |    68.6    |
| 15     |    86.1    |    86.7    |    69.8    |    70.6    |
| 20     |    86.1    |    86.9    |    70.3    |    71.0    |
| **30** |  **87.2**  |  **88.2**  |  **71.6**  |  **72.6**  |
| 50     |    86.5    |    87.7    |    71.6    |    72.6    |
| all    |    87.1    |    87.6    |    71.9    |    72.8    |

[FIGURE — maxp_sweep.png] Top-1 vs. MAXP, marking the sweet spot at 30, beside Table 2.
(Table image: `tabla_maxp.png`.)

### 5.3 Clustered vs. cluster-free nodes

Table 3 compares the **clustered** variant (one centroid per character = one node) with the
**cluster-free** variant (one node per crop). The two trade off: clustering favours Book accuracy,
while cluster-free favours Page accuracy.

**Table 3 — Clustered vs. cluster-free (Book / Page, Top-1 / P@10n, %).**
Source: `results/exp_sin_cluster.txt`.

| Variant                       | Book Top-1 / P@10n | Page Top-1 / P@10n |
|-------------------------------|:------------------:|:------------------:|
| Clustered (reference)         |    87.2 / 88.2     |    71.6 / 72.6     |
| Cluster-free (one crop = node)|    86.8 / 87.6     |  **74.8 / 74.8**   |

The **web demo** uses the cluster-free model (`encoder_nocluster.pt`) as the best all-round option;
its gallery contains 6,162 graphs over 1,048 books.

[FIGURE — tabla_cluster.png] Optional table image; Table 3 suffices.

### 5.4 Multi-scale query (group size)

Table 4 varies the number of pages grouped into a query. Single-page queries perform best.

**Table 4 — Multi-scale (Book / Page, %).** Sources: `results/multiscale_mix.txt`, `ms_A.txt`, `ms_B.txt`.

| Configuration                          | Book Top-1 / P@10n | Page Top-1 / P@10n |
|----------------------------------------|:------------------:|:------------------:|
| Single-page groups (best)              |      **87.9**      |         —          |
| MIX (all-1 + 3×[2–5], KPB = 20)        |    87.3 / 88.1     |    71.6 / 72.3     |

[FIGURE — groupsize_sweep.png] Top-1 vs. group size, showing single-page is best, beside Table 4.
(Table image: `tabla_multiscale.png`.)

### 5.5 Distillation objectives

Table 5 compares training objectives (all: DIM = 512, hard negatives, training page-graphs; 973 books,
943 train / 30 val). A plain **attention-pooling** objective is best; adding node-to-node distillation
(JOIN) or an nDCG surrogate hurts.

**Table 5 — Distillation (GROUP / PAGE, Top-1 / P@10n, %).** Source: `results/distillation_results.txt`.

| Variant           | GROUP Top-1 / P@10n | PAGE Top-1 / P@10n |
|-------------------|:-------------------:|:------------------:|
| **AP only**       |   **82.2 / 83.1**   |  **62.1 / 63.1**   |
| JOIN + AP + nDCG  |     66.2 / 66.9     |    58.0 / 58.7     |
| nDCG only         |     59.5 / 60.4     |    53.4 / 52.9     |

[FIGURE — tabla_destilacion.png] Optional table image; Table 5 suffices.

### 5.6 Recall@k

[FIGURE — recall_at_k.png] Recall@k curve. Reference values: Recall@1 ≈ 87.6, Recall@5 ≈ 93,
Recall@10 ≈ 93.8. Place at the start of the quantitative results or next to Table 2. (Verify that
Recall@1 = 87.6 is consistent with the headline Book Top-1 of 86.8–87.2.)

---

## 6. Analysis: content vs. handwriting

A natural concern is whether the encoder secretly performs writer identification — keying on the
*handwriting* — rather than on the *content* of the names. We test this directly with a control
experiment: we rerun the entire pipeline but replace character names with ordinary **dialogue words**.
If the model relied on handwriting style, it would still work; if it relies on name content, it must
collapse.

**It collapses to chance (~0.2–1.5 %).** This establishes that the system identifies books by the
**content of the character names**, not by stroke style — it is not writer identification.

**Table 6 — Control experiment (dialogue words, Top-1 / P@10n, %).**
Source: `results/resultados_dialogo.txt`.

| Method                          | Level | Queries | Top-1 | P@10n |
|---------------------------------|-------|:-------:|:-----:|:-----:|
| Encoder (attention, ours)       | GROUP |   974   | 0.70  | 1.45  |
| Encoder (attention, ours)       | PAGE  |  3,571  | 1.05  | 1.50  |
| Node-to-node (untrained)        | GROUP |   974   |  1.2  |  1.1  |
| Node-to-node (untrained)        | PAGE  |  3,571  |  1.5  |  1.6  |

[FIGURE — tabla_dialogo.png and/or shuffle_decay.png] The dialogue-word table and the decay curve as
strokes/content are shuffled or substituted. Place together here — this is the paper's key argument.
(`palabrasdialogo.png` shows example dialogue crops.)

---

## 7. Qualitative results

[FIGURE — retrieval_A4.png (if not already used in §4) or a qualitative panel] Query + top-5 real
books, colour-coded green/red (hit/miss), with a small 512-d cube. State in the caption that retrieval
is **book-level** (it recovers the book, not the page).

[FIGURE — match_paginas_0000009808_29_33.png] Visual crop↔character matching (a query crop paired with
the corresponding node in the retrieved book's graph, with the visual similarity). Illustrates the
fine-grained evidence step.

*Convention:* qualitative = real images with green/red coding; quantitative = tables and the Recall@k
curve.

---

## 8. Interactive demo (supplementary)

An interactive demo of the pipeline (`demo_server.py` + `demo_page.html`; CPU; cluster-free model; port
8123 on host cudahpc13) walks through six panels: (1) query page → (2) name crops with attention
weights → (3) the query graph (the induced subgraph of the page's characters with their real
co-occurrence edges) → (4) top-5 retrieval with cosine scores and a ✓/✗ verdict → (5) the full training
graph of the retrieved book (gold nodes = characters present in the query) → (6) visual crop↔character
matching. It supports a zoomable query image (lightbox), cross-hover, and clickable steps.

The logical order matters: (1→2→3→4) is the forward pass that *decides*; (5, 6) are *post-hoc*
explanation. The verdict is panel 4 (cosine ranking + ✓correct + the margin over the runner-up).

Possible future demo improvements (not required for the paper): a "random page" button plus a
"show failures" toggle (to dispel cherry-picking concerns), a "names → dialogue words" toggle (the
collapse of §6, made interactive), and an explicit visualisation of the 512-d vector between the graph
(step 3) and retrieval (step 4).

---

## 9. Implementation details and artefacts

Saved models (`/data/113-1/users/msiles/models/`):

- `encoder_ap.pt` + `gallery.pkl` — **clustered** → Book 87.2 / Page 71.6.
- `encoder_nocluster.pt` + `gallery_nocluster.pkl` — **cluster-free** (demo) → Book 86.8 / Page 74.8;
  gallery of 6,162 graphs over 1,048 books.

Per-book data (`/data/113-1/users/msiles/teatro_results/{vol}/`): `feats_encoder.pkl`,
`strings_tridis.pkl`, `graph_TAG.json` (nodes + co-occurrence edges), `centroids_train_TAG_named.pkl`.
Images: `/data/123-1/datasets/AnyScript/binarized/{vol}/{vol}_{page}.png`. Graphs:
`/data/113-1/users/msiles/grafos/{train,test}_graphs.pkl`.

A **potential baseline** (not yet directly comparable): `baseline_visual_v1/` (a GraphConv GNN with
triplet loss, visual-only) reaches 94.5 / 64.9 but over only 419 books; it must be re-evaluated on the
974-book split before comparison. Copied to `/data/113-1/users/msiles/baseline_visual_v1/`.

---

## 10. Limitations and future work

- **Baseline comparability.** The visual GNN baseline is evaluated on a smaller split (419 books) and
  is not yet directly comparable; a re-evaluation on the 974-book split is pending.
- **Consistency check.** Confirm that the reported Recall@1 (87.6) is fully consistent with the
  headline Book Top-1 (86.8–87.2).
- **Cluster vs. cluster-free trade-off.** Clustering helps Book accuracy but slightly hurts Page
  accuracy; a principled way to get the best of both remains open.
- **Dependence on name legibility.** The method leans on the OCR feature extractor recovering enough of
  each name; very degraded pages may weaken the cast signal.

---

## 11. Conclusion

We cast the identification of handwritten theatre books as a graph-retrieval problem over the cast of
characters, and show that a compact 512-d descriptor produced by attention pooling over a
character-co-occurrence graph suffices to recover the correct book with 87.2 % Book Top-1 on 974 books.
A control experiment demonstrates that the signal is the *content* of the names, not handwriting style,
placing the method firmly outside writer identification. The ablation isolates page-graphs as the
critical ingredient.

---

## Appendix A — Figure inventory (`graficos/`) and placement

| File                                    | Goes in            | Illustrates |
|-----------------------------------------|--------------------|-------------|
| `pipielinefull.png`                     | §4.1 (method fig.) | Full page → graph → 512-d pipeline |
| `retrieval_A4.png`                      | §4.3 / §7          | Retrieval schematic (query ↔ gallery) |
| `dataset_stats.png`                     | §3                 | Corpus statistics |
| `split_scheme.png`                      | §3                 | `uniq[5::10]` split |
| `ablation_bars.png` / `tabla_ablation.png` | §5.1 (Table 1)  | Ablation |
| `maxp_sweep.png` / `tabla_maxp.png`     | §5.2 (Table 2)     | MAXP sweep |
| `tabla_cluster.png`                     | §5.3 (Table 3)     | Clustered vs. cluster-free |
| `groupsize_sweep.png` / `tabla_multiscale.png` | §5.4 (Table 4) | Multi-scale |
| `tabla_destilacion.png`                 | §5.5 (Table 5)     | Distillation |
| `recall_at_k.png`                       | §5.6               | Recall@k |
| `layer_evolution_top1.png`              | §4.2 / appendix    | Optimal ViTSTR layer |
| `attn_matrix_*.png` (×4)                | appendix           | Attention weights (use 1–2) |
| `tabla_dialogo.png` / `shuffle_decay.png` / `palabrasdialogo.png` | §6 (Table 6) | Control: content vs. handwriting |
| `match_paginas_0000009808_29_33.png`    | §7                 | Visual crop↔character matching |
| `QUERY (1).png`                         | §1 (teaser)        | Example query |

## Appendix B — Key numbers at a glance

- **Headline result:** Book Top-1 **87.2 %** / Page Top-1 **71.6 %** (MAXP = 30, clustered).
- **Cluster-free (demo):** Book 86.8 / Page 74.8.
- **Recall@1 ≈ 87.6, @5 ≈ 93, @10 ≈ 93.8.**
- **Control (dialogue words):** ~0.2–1.5 % → identification is by content, not handwriting.
- **Data:** 974 books, 6,088 booklets, 6.25 booklets/book.
- **Critical ingredient:** page-graphs (ablation: 56.5 → 84.0 Book Top-1 when added).

## Appendix C — Reproducibility (scripts, in `/home/msiles/project/`)

- **Extraction / clustering:** `test_clustering.py`, `test_clustering_hybrid.py`,
  `make_train_centroids.py`, `make_centroids.py`, `relabel_auto.py`, `qwen_reparto.py`, `test_graph.py`.
- **Training:** `train_encoder_ap.py`, `SIMPLE_encoder_ap.py`, `train_and_save_nocluster.py`,
  `train_graphvec_distill3.py`, `multiscale_train.py`, `multiscale_build.py`, `multiscale_mix.py`.
- **Evaluation:** `eval_unificado_norm.py`, `ablation_table.py`, `maxp_sweep.py`, `exp_sin_cluster.py`.
- **Control experiment:** `exp_dialogo.py`, `exp_dialogo_n2n.py`, `exp_shuffle_trazo.py`,
  `plot_shuffle_decay.py`.
- **Figures:** `dataset_stats_figs.py`, `tablas_resultados.py`, `retrieval_qualitative.py`,
  `recall_curve.py`, `layer_evolution.py`, `demo_matriz_atencion.py`.
- **Demo:** `demo_server.py`, `demo_page.html`.

Environment: Python at `/data/113-1/users/msiles/envs/vllm/bin/python3`; host cudahpc13.
(Note: `/home` is an unstable, frequently full NFS mount — keep anything important under
`/data/113-1/users/msiles/`.)
