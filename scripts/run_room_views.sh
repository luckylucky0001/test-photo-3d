#!/bin/bash
# How many photos of a whole room? Re-run the 11 room-size rooms with 8 and 32 photos (16 is in results/room_size),
# reconstruction only, then compare scale / size with the laser scan (scripts/eval_room_views.py). Offline.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
rooms="eth3d/office"
for s in data/mapa_bench/scannetppv2/*/; do rooms="$rooms scannetppv2/$(basename $s)"; done
for n in 8 32; do
  for r in $rooms; do
    d=results/room_size_views/${n}v/${r/\//_}
    [ -f $d/recon/cameras.json ] && continue
    mkdir -p $d
    echo "=== $(date +%H:%M:%S) $n photos $r"
    envs/mapa/bin/python -W ignore deploy/recon.py --images data/mapa_bench/$r/images --out $d/recon \
      --model mapanything_apache --max-views $n --precision fp32 > $d/recon.log 2>&1 || echo "FAILED $n $r"
  done
done
envs/spatiallm/bin/python -W ignore scripts/eval_room_views.py
echo done
