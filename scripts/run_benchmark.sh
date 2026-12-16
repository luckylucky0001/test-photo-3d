#!/bin/bash
# Run the dense N-view benchmark for all models, fully offline.
# Network is blocked for the Python processes by pointing every proxy variable at a closed local port,
# on top of HF_HUB_OFFLINE=1 -> any attempt to download something fails loudly instead of silently.
#
# Usage: scripts/run_benchmark.sh "4 8" "mapanything mapanything_apache vggt ..." [sets_per_scene]
# Nothing here is installed as a service / launch agent; it runs in the foreground and exits.
set -u
cd "$(dirname "$0")/.."

VIEWS=${1:-"8 4"}
MODELS=${2:-"mapanything mapanything_apache vggt da3_giant da3_large da3_nested pi3 worldmirror anysplat"}
SETS=${3:-5}

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY NO_PROXY="" no_proxy=""

mkdir -p logs
for n in $VIEWS; do
  for m in $MODELS; do
    out="results/dense_n_view/$m/${n}v/summary.json"
    if [ -f "$out" ]; then echo "skip $m ${n}v (done)"; continue; fi
    echo "=== $(date '+%H:%M:%S') $m ${n} views"
    envs/mapa/bin/python -W ignore bench/dense_n_view_mps.py --model "$m" --num-views "$n" \
      --sets-per-scene "$SETS" --workers 6 > "logs/bench_${m}_${n}v.log" 2>&1
    status=$?
    tail -1 "logs/bench_${m}_${n}v.log"
    [ $status -ne 0 ] && echo "FAILED $m ${n}v (see logs/bench_${m}_${n}v.log)"
  done
done
echo "=== $(date '+%H:%M:%S') all done"
