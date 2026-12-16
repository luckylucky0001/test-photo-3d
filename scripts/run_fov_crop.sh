#!/bin/bash
# Controlled field-of-view experiment on ScanNet++ (8 views, same rooms / frames / input size as the main benchmark):
# center-crop the 124-degree undistorted DSLR frames to a narrower horizontal FOV and rerun.
# Usage: scripts/run_fov_crop.sh "85" "mapanything_apache vggt da3_giant pi3 worldmirror"
# Foreground only, exits when done; nothing is installed as a service.
set -u
cd "$(dirname "$0")/.."
FOVS=${1:-"85"}
MODELS=${2:-"mapanything_apache vggt da3_giant pi3 worldmirror"}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY NO_PROXY="" no_proxy=""
mkdir -p logs
for fov in $FOVS; do
  for m in $MODELS; do
    out="results/dense_n_view_fov${fov}/$m/8v/summary.json"
    if [ -f "$out" ]; then echo "skip $m fov$fov (done)"; continue; fi
    echo "=== $(date '+%H:%M:%S') $m fov $fov"
    envs/mapa/bin/python -W ignore bench/dense_n_view_mps.py --model "$m" --num-views 8 --datasets scannetppv2 \
      --sets-per-scene 5 --fov-crop "$fov" --tag "fov${fov}" > "logs/bench_${m}_8v_fov${fov}.log" 2>&1 \
      || echo "FAILED $m fov$fov"
  done
done
echo "=== $(date '+%H:%M:%S') fov crop done"
