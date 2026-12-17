#!/bin/bash
# Scale from phone AR camera positions: rerun key models on ETH3D (8 views) with the cam_scaled_dist_rel_err metric.
# Waits for the other benchmark queues. Foreground only, exits when done.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY NO_PROXY="" no_proxy=""
while pgrep -f "run_mapa_16v.sh|run_room_ar.sh|bench/dense_n_view_mps.py|deploy/recon.py|deploy/layout.py" > /dev/null; do sleep 20; done
run() {  # name model tag extra-args...
  local name=$1 model=$2 tag=$3; shift 3
  [ -f "results/dense_n_view_$tag/$model/8v/summary.json" ] && return
  echo "=== $(date '+%H:%M:%S') $name"
  envs/mapa/bin/python -W ignore bench/dense_n_view_mps.py --model "$model" --num-views 8 --sets-per-scene 5 \
    --datasets eth3d --tag "$tag" "$@" > "logs/camscale_$name.log" 2>&1 || echo "FAILED $name"
}
run mapa_apache_posed mapanything_apache camscale_posed --mapa-inputs posed
run da3_large da3_large camscale
run da3_giant da3_giant camscale
run mapa_apache mapanything_apache camscale
echo "=== $(date '+%H:%M:%S') camscale done"
