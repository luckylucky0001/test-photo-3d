#!/bin/bash
# Room size vs laser-scan ground truth: 10 ScanNet++ rooms + ETH3D office.
# 16 photos -> MapAnything-Apache -> SpatialLM (greedy) -> compare length / width / ceiling height with the laser scan.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
O=results/room_size
mkdir -p $O
rooms="eth3d/office"
for s in data/mapa_bench/scannetppv2/*/; do rooms="$rooms scannetppv2/$(basename $s)"; done
for r in $rooms; do
  d=$O/${r/\//_}
  [ -f $d/layout/summary.json ] && continue
  echo "=== $(date +%H:%M:%S) $r"
  envs/mapa/bin/python -W ignore deploy/recon.py --images data/mapa_bench/$r/images --out $d/recon \
    --model mapanything_apache --max-views 16 --precision fp32 > $d.recon.log 2>&1 || { echo "FAILED recon $r"; continue; }
  envs/spatiallm/bin/python -W ignore deploy/layout.py --points $d/recon/points.ply --cameras $d/recon/cameras.json \
    --out $d/layout --decode greedy > $d.layout.log 2>&1 || echo "FAILED layout $r"
done
OPENCV_IO_ENABLE_OPENEXR=1 envs/mapa/bin/python -W ignore scripts/eval_room_size.py --fuse-eth3d office
envs/spatiallm/bin/python -W ignore scripts/eval_room_size.py
echo done
