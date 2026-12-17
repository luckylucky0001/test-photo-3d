#!/bin/bash
# Room size with phone-AR camera poses: the 11 room-size rooms again, 16 photos, but recon.py also gets each photo's
# intrinsics + metric pose (ground truth standing in for ARKit / ARCore, scripts/make_ar_cameras.py) and rescales the
# result to those camera positions. Then SpatialLM (greedy) and scripts/eval_room_size.py --dir results/room_size_ar. Offline, foreground only.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
# MODEL / O / ROOMS can be overridden, e.g. MODEL=da3_large O=results/room_size_ar_da3_large ROOMS=eth3d/office
while pgrep -f "run_mapa_16v.sh|run_camscale.sh|bench/dense_n_view_mps.py" > /dev/null; do sleep 20; done
MODEL=${MODEL:-mapanything_apache}
O=${O:-results/room_size_ar}
mkdir -p $O data/ar_cameras
rooms=${ROOMS:-}
if [ -z "$rooms" ]; then
  rooms="eth3d/office"
  for s in data/mapa_bench/scannetppv2/*/; do rooms="$rooms scannetppv2/$(basename $s)"; done
fi
for r in $rooms; do
  n=${r/\//_}
  d=$O/$n
  [ -f $d/layout/summary.json ] && continue
  mkdir -p $d
  echo "=== $(date +%H:%M:%S) $r"
  envs/mapa/bin/python scripts/make_ar_cameras.py --scene data/mapa_bench/$r --out data/ar_cameras/$n.json > /dev/null
  envs/mapa/bin/python -W ignore deploy/recon.py --images data/mapa_bench/$r/images --out $d/recon \
    --cameras data/ar_cameras/$n.json --model $MODEL --max-views 16 --precision fp32 \
    > $d/recon.log 2>&1 || { echo "FAILED recon $r"; continue; }
  envs/spatiallm/bin/python -W ignore deploy/layout.py --points $d/recon/points.ply --cameras $d/recon/cameras.json \
    --out $d/layout --decode greedy > $d/layout.log 2>&1 || echo "FAILED layout $r"
done
envs/spatiallm/bin/python -W ignore scripts/eval_room_size.py --dir $O --title "16 photos each + AR intrinsics and metric poses (ground truth), $MODEL rescaled to the camera positions -> SpatialLM greedy"
echo "=== $(date +%H:%M:%S) room AR done"
