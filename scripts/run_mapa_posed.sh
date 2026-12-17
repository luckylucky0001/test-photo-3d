#!/bin/bash
# MapAnything-Apache with GT intrinsics + GT metric camera poses (what ARKit / ARCore tracking would provide, minus
# its drift), 8 views, both datasets. Waits for the rerun queue to free the GPU. Foreground only, exits when done.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY NO_PROXY="" no_proxy=""
while pgrep -f "bench/dense_n_view_mps.py" > /dev/null || pgrep -f "run_mapa_rerun.sh" > /dev/null; do sleep 20; done
[ -f results/dense_n_view_posed/mapanything_apache/8v/summary.json ] && exit 0
echo "=== $(date '+%H:%M:%S') mapanything_apache posed"
envs/mapa/bin/python -W ignore bench/dense_n_view_mps.py --model mapanything_apache --num-views 8 --sets-per-scene 5 \
  --mapa-inputs posed --tag posed > logs/rerun_mapanything_apache_8v_posed.log 2>&1 || echo "FAILED posed"
echo "=== $(date '+%H:%M:%S') posed done"
