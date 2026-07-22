#!/bin/bash
G=$1; LIST=$2
LOG=/home/msiles/project/honest_g${G}.log
cd /home/msiles/project
while ! grep -q "WORKER GPU$G FIN" "$LOG" 2>/dev/null; do
  bash /home/msiles/project/honest_worker.sh $G $LIST
  sleep 5
done
