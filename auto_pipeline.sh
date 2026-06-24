#!/bin/bash
# Pipeline automático multi-GPU para los volúmenes nuevos (en project, no en data).
# Por volumen: fase1 → qwen_reparto(15 pág) → fase2(híbrido).
# Imágenes: project guarda clusters_encoder (primero) + clusters_hybrid_reparto (final).
#           data SOLO guarda clusters_hybrid_reparto (no el encoder).
set -u
BASE=/data/113-1/users/msiles/teatro_results
PROJ=/home/msiles/project/test_clusters
PY=/data/113-1/users/msiles/envs/vllm/bin/python
TAG=tridis_a0.50_t0.30
NGPU=3
cd /home/msiles/project

# volúmenes: carpeta en project pero sin resultado en data
VOLS=()
for d in "$PROJ"/0*/; do V=$(basename "$d"); [ -d "$BASE/$V" ] || VOLS+=("$V"); done

process_vol() {
  local V=$1 G=$2 LOG=$3
  mkdir -p "$BASE/$V" "$PROJ/$V"
  echo "[$(date +%H:%M)] $V GPU$G FASE1" >> "$LOG"
  rm -f "$BASE/$V"/feats*.pkl
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE $PY test_clustering.py >> "$LOG" 2>&1
  [ -f "$BASE/$V/feats_encoder.pkl" ] || { echo "$V FASE1 FAIL" >> "$LOG"; return; }
  cp "$BASE/$V/feats_encoder.pkl" "$BASE/$V/feats.pkl"
  cp "$BASE/$V/clusters_encoder_thresh0.30.png" "$PROJ/$V/" 2>/dev/null

  echo "[$(date +%H:%M)] $V QWEN_REPARTO" >> "$LOG"
  REP=$(CUDA_VISIBLE_DEVICES=$G VOL_ID=$V NPAGES=15 OUT_BASE=$BASE $PY qwen_reparto.py 2>>"$LOG" \
        | awk '/REPARTO PROPUESTO/{f=1;next} f&&NF{print;exit}')
  echo "$V REPARTO => $REP" >> "$LOG"
  [ -z "$REP" ] && { echo "$V SIN REPARTO, salto" >> "$LOG"; rm -f "$BASE/$V"/feats*.pkl; return; }

  echo "[$(date +%H:%M)] $V FASE2" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE STR_SRC=tridis ALPHA=0.50 THRESH=0.30 \
    ANCHOR_THR=0.45 MIN_NEW=10 REPARTO="$REP" $PY test_clustering_hybrid.py >> "$LOG" 2>&1

  cp "$BASE/$V/clusters_hybrid_${TAG}_reparto.png" "$PROJ/$V/" 2>/dev/null

  # MOMENTO 2: qwen_relabel mira los clusters → propone nombre real de los NUEVO
  echo "[$(date +%H:%M)] $V QWEN_RELABEL" >> "$LOG"
  RLOUT=$(CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE TAG=$TAG REPARTO="$REP" $PY qwen_relabel.py 2>>"$LOG")
  RENAME=$(echo "$RLOUT" | grep '^RENAME=' | sed 's/^RENAME=//' | tr -d '"')
  DROP=$(echo "$RLOUT"   | grep '^DROP='   | sed 's/^DROP=//'   | tr -d '"')
  echo "$V RENAME => $RENAME | DROP => $DROP" >> "$LOG"

  # relabel → labels/characters limpios; make_centroids (feats aún presente); grafo
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE TAG=$TAG RENAME="$RENAME" DROP="$DROP" $PY relabel.py >> "$LOG" 2>&1
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE TAG=$TAG $PY make_centroids.py >> "$LOG" 2>&1
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE TAG=${TAG}_named MIN_EDGE=2 $PY test_graph.py >> "$LOG" 2>&1

  # limpieza: encoder fuera de DATA, feats fuera, y chatarra pre-_named
  rm -f "$BASE/$V/clusters_encoder_thresh0.30.png" "$BASE/$V"/feats*.pkl
  rm -f "$BASE/$V/characters_${TAG}.json" "$BASE/$V/labels_${TAG}.pkl" \
        "$BASE/$V/centroids_${TAG}.pkl" "$BASE/$V/graph_${TAG}.png" "$BASE/$V/graph_${TAG}.json"
  echo "[$(date +%H:%M)] $V DONE FULL (reparto: $REP)" >> "$LOG"
}

worker() {
  local G=$1 LOG=/tmp/auto_gpu$G.log; : > "$LOG"
  local i=0
  for V in "${VOLS[@]}"; do
    [ $((i % NGPU)) -eq $G ] && process_vol "$V" "$G" "$LOG"
    i=$((i+1))
  done
  echo "GPU$G FIN $(date +%H:%M)" >> "$LOG"
}

echo "INICIO $(date) | ${#VOLS[@]} volúmenes en $NGPU GPUs" > /tmp/auto_pipeline.log
for G in $(seq 0 $((NGPU-1))); do worker $G & done
wait
echo "TODO FIN $(date)" >> /tmp/auto_pipeline.log
