#!/bin/bash
# Espera una 2ª GPU libre (distinta de GPU1, que usa el proceso 1) y lanza proceso 2
# sobre la lista AL REVÉS, en modo solo-data. Cooperan vía marcador .done.
set -u
EXCL=${EXCL:-1}            # GPU a excluir (la del proceso 1)
THRESH=${THRESH:-4000}
cd /home/msiles/project
echo "[$(date +%H:%M)] esperando 2ª GPU (libre, != GPU$EXCL)..." >> /tmp/v2_rest2.log
while true; do
  G=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F', ' -v t=$THRESH -v ex=$EXCL '$1!=ex && $2<t {print $1; exit}')
  if [ -n "$G" ]; then
    echo "[$(date +%H:%M)] 2ª GPU libre: GPU$G -> lanzo proceso 2 (lista invertida)" >> /tmp/v2_rest2.log
    tac /tmp/vols_rest.txt 2>/dev/null | tr '\n' ' ' > /tmp/vols_rest_rev.txt || tr ' ' '\n' < /tmp/vols_rest.txt | tac | tr '\n' ' ' > /tmp/vols_rest_rev.txt
    NO_PROJECT=1 GPUS="$G" bash auto_pipeline_v2.sh $(cat /tmp/vols_rest_rev.txt) >> /tmp/v2_rest2.log 2>&1
    echo "[$(date +%H:%M)] PROCESO 2 TERMINADO" >> /tmp/v2_rest2.log
    break
  fi
  sleep 60
done
