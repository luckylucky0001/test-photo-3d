#!/bin/bash
# Does metric scale get better with more photos on rooms the model has never seen? MapAnything-Apache, images only,
# 16 views, ETH3D. Waits until the rerun and posed queues are done. Foreground only, exits when done.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY NO_PROXY="" no_proxy=""
while pgrep -f "run_mapa_rerun.sh|run_mapa_posed.sh|bench/dense_n_view_mps.py" > /dev/null; do sleep 20; done
[ -f results/dense_n_view/mapanything_apache/16v/summary.json ] && exit 0
echo "=== $(date '+%H:%M:%S') mapanything_apache 16v eth3d"
envs/mapa/bin/python -W ignore bench/dense_n_view_mps.py --model mapanything_apache --num-views 16 --sets-per-scene 5 \
  --datasets eth3d > logs/rerun_mapanything_apache_16v.log 2>&1 || echo "FAILED 16v"
echo "=== $(date '+%H:%M:%S') 16v done"
