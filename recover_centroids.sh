#!/bin/bash
# Recupera centroids_*_named.pkl de los volúmenes que los perdieron.
# Por cada volumen, prueba juegos de márgenes hasta que el nº de recortes
# alinee con labels_named (make_centroids exit 0). Desacoplado de la sesión.
set -u
BASE=/data/113-1/users/msiles/teatro_results
PY=/data/113-1/users/msiles/envs/vllm/bin/python
TAG=tridis_a0.50_t0.30
LOG=/tmp/recover_centroids.log
cd /home/msiles/project
: > "$LOG"

# márgenes a probar: "NAME_WIDTH TOP BOT LEFT"
MARGINS=("400 34 30 18" "300 12 15 8" "380 30 25 15")

echo "INICIO $(date)" >> "$LOG"
for d in "$BASE"/*/; do
  V=$(basename "$d")
  # afectado = tiene labels_named y NO tiene centroids_named
  ls "$d"/labels_*_named.pkl >/dev/null 2>&1 || continue
  ls "$d"/centroids_*_named.pkl >/dev/null 2>&1 && { echo "$V: ya tiene centroide, salto" >> "$LOG"; continue; }

  echo "=== $V ===" >> "$LOG"
  OK=0
  for m in "${MARGINS[@]}"; do
    set -- $m
    rm -f "$d"/feats_encoder.pkl "$d"/feats.pkl
    CUDA_VISIBLE_DEVICES=0 VOL_ID=$V OUT_BASE=$BASE NAME_WIDTH=$1 TOP_MARGIN=$2 BOT_MARGIN=$3 LEFT_PAD=$4 \
      $PY test_clustering.py >> "$LOG" 2>&1
    cp "$d"/feats_encoder.pkl "$d"/feats.pkl 2>/dev/null
    if CUDA_VISIBLE_DEVICES=0 VOL_ID=$V OUT_BASE=$BASE TAG=$TAG $PY make_centroids.py >> "$LOG" 2>&1; then
      echo "$V: OK con márgenes [$m]" >> "$LOG"
      OK=1; break
    else
      echo "$V: no alinea con [$m], pruebo siguiente" >> "$LOG"
    fi
  done
  [ "$OK" = 0 ] && echo "$V: ⚠️ NINGÚN margen alineó" >> "$LOG"
  rm -f "$d"/feats_encoder.pkl "$d"/feats.pkl   # limpieza
done
echo "FIN $(date)" >> "$LOG"