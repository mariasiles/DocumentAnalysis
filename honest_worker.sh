#!/bin/bash
G=$1; LIST=$2
B=/data/113-1/users/msiles/teatro_results
PY=/data/113-1/users/msiles/envs/vllm/bin/python
TAG=tridis_a0.50_t0.30
cd /home/msiles/project
while read V; do
  [ -z "$V" ] && continue
  [ -f "$B/$V/centroids_train_${TAG}_named.pkl" ] && continue
  if [ ! -f "$B/$V/feats_encoder.pkl" ]; then
    CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$B $PY test_clustering.py > /tmp/refase1_$V.log 2>&1
  fi
  CUDA_VISIBLE_DEVICES=$G VOL_ID=$V OUT_BASE=$B TAG=$TAG $PY make_train_centroids.py >> /home/msiles/project/honest_g${G}.log 2>&1
done < $LIST
echo "WORKER GPU$G FIN $(date)" >> /home/msiles/project/honest_g${G}.log
