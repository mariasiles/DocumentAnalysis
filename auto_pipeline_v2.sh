#!/bin/bash
# Pipeline v2: igual que auto_pipeline.sh pero el etiquetado usa relabel_auto
# (fuzzy contra reparto + VLM por-cluster) en vez de qwen_relabel.
# Guarda en project las 3 cosas de siempre: clusters_encoder, clusters_hybrid_reparto, graph.
set -u
BASE=/data/113-1/users/msiles/teatro_results
PROJ=/home/msiles/project/test_clusters
PY=/data/113-1/users/msiles/envs/vllm/bin/python
TAG=tridis_a0.50_t0.30
cd /home/msiles/project

VOLS=("$@")   # se pasan por argumento
read -ra GPUS <<< "${GPUS:-0 1 2 3}"   # GPUs a usar; las paso yo tras comprobar libres

process_vol() {
  local V=$1 G=$2 LOG=$3
  # RESUMIBLE: solo salta si terminó del TODO (marcador .done al final) -> recupera tras un corte
  if [ -f "$BASE/$V/.done" ]; then
    echo "[$(date +%H:%M)] $V ya hecho (.done), salto" >> "$LOG"; return
  fi
  mkdir -p "$BASE/$V"
  [ "${NO_PROJECT:-0}" = 1 ] || mkdir -p "$PROJ/$V"
  echo "[$(date +%H:%M)] $V GPU$G FASE1" >> "$LOG"
  rm -f "$BASE/$V"/feats*.pkl
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE $PY test_clustering.py >> "$LOG" 2>&1
  [ -f "$BASE/$V/feats_encoder.pkl" ] || { echo "$V FASE1 FAIL" >> "$LOG"; return; }
  cp "$BASE/$V/feats_encoder.pkl" "$BASE/$V/feats.pkl"
  [ "${NO_PROJECT:-0}" = 1 ] || cp "$BASE/$V/clusters_encoder_thresh0.30.png" "$PROJ/$V/" 2>/dev/null   # cosa 1

  echo "[$(date +%H:%M)] $V QWEN_REPARTO" >> "$LOG"
  REP=$(CUDA_VISIBLE_DEVICES=$G VOL_ID=$V NPAGES=15 OUT_BASE=$BASE $PY qwen_reparto.py 2>>"$LOG" \
        | awk '/REPARTO PROPUESTO/{f=1;next} f&&NF{print;exit}')
  echo "$V REPARTO => $REP" >> "$LOG"
  [ -z "$REP" ] && { echo "$V SIN REPARTO, salto" >> "$LOG"; rm -f "$BASE/$V"/feats*.pkl; return; }

  echo "[$(date +%H:%M)] $V FASE2" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE STR_SRC=tridis ALPHA=0.50 THRESH=0.30 \
    ANCHOR_THR=0.45 MIN_NEW=10 REPARTO="$REP" $PY test_clustering_hybrid.py >> "$LOG" 2>&1
  [ "${NO_PROJECT:-0}" = 1 ] || cp "$BASE/$V/clusters_hybrid_${TAG}_reparto.png" "$PROJ/$V/" 2>/dev/null   # cosa 2

  # ETIQUETADO: relabel_auto (fuzzy + VLM por-cluster), aplica directamente
  echo "[$(date +%H:%M)] $V RELABEL_AUTO" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE TAG=$TAG REPARTO="$REP" \
    USE_VLM=1 APPLY=1 $PY relabel_auto.py >> "$LOG" 2>&1

  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE TAG=$TAG $PY make_centroids.py >> "$LOG" 2>&1
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$BASE TAG=${TAG}_named MIN_EDGE=2 $PY test_graph.py >> "$LOG" 2>&1
  [ "${NO_PROJECT:-0}" = 1 ] || cp "$BASE/$V/graph_${TAG}_named.png" "$PROJ/$V/" 2>/dev/null   # cosa 3

  rm -f "$BASE/$V"/feats*.pkl   # encoder NO se borra de data (queda como las otras 2; project es espejo)
  rm -f "$BASE/$V/characters_${TAG}.json" "$BASE/$V/labels_${TAG}.pkl" \
        "$BASE/$V/centroids_${TAG}.pkl" "$BASE/$V/graph_${TAG}.png" "$BASE/$V/graph_${TAG}.json"
  touch "$BASE/$V/.done"   # marcador: terminó las 5 etapas (para resumir tras un corte)
  echo "[$(date +%H:%M)] $V DONE FULL (reparto: $REP)" >> "$LOG"
}

# un worker por GPU (máx las que pase en GPUS); cada uno procesa su parte en serie
worker() {
  local gi=$1 G=${GPUS[$gi]} LOG=/tmp/v2_gpu${GPUS[$gi]}.log; : > "$LOG"
  local ng=${#GPUS[@]} i=0
  for V in "${VOLS[@]}"; do
    if [ $((i % ng)) -eq "$gi" ]; then echo "-> $V en GPU$G"; process_vol "$V" "$G" "$LOG"; fi
    i=$((i+1))
  done
}
for gi in "${!GPUS[@]}"; do worker "$gi" & done
wait
echo "TODOS FIN $(date)"
