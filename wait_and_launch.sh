#!/bin/bash
# Espera a que haya >=2 GPUs libres (mem usada < THRESH MiB) y lanza auto_pipeline_v2
# sobre los volúmenes pasados. Pensado para correr desligado (setsid nohup).
set -u
THRESH=${THRESH:-4000}
VOLSFILE=$1
LOG=${2:-/tmp/v2_batchB.log}
cd /home/msiles/project

echo "[$(date +%H:%M)] esperando 2 GPUs libres (<${THRESH}MiB)..." >> "$LOG"
while true; do
  mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
                      | awk -F', ' -v t=$THRESH '$2<t{print $1}')
  if [ "${#FREE[@]}" -ge 1 ]; then
    USE="${FREE[0]}"; [ "${#FREE[@]}" -ge 2 ] && USE="${FREE[0]} ${FREE[1]}"   # máx 2, pero con 1 ya arranca
    echo "[$(date +%H:%M)] libres: ${FREE[*]} -> uso GPU(s): $USE" >> "$LOG"
    GPUS="$USE" bash auto_pipeline_v2.sh $(cat "$VOLSFILE") >> "$LOG" 2>&1
    echo "[$(date +%H:%M)] BATCH TERMINADO" >> "$LOG"
    break
  fi
  sleep 30
done