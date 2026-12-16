#!/bin/bash
# End-to-end demo of the "photos of a room -> 3D -> layout -> does the furniture fit" pipeline, offline.
# Input: 24 DSLR photos of ScanNet++ scene 95b9971d01 (a real room). As a reference, the same layout step
# is also run on the scene's laser-scanned ground-truth mesh.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY
S=data/mapa_bench/scannetppv2/95b9971d01
D=data/demo/95b9971d01_24
O=results/demo_95b9971d01
FIT=2.0x0.9x0.85   # e.g. a 3-seat sofa
mkdir -p "$D" "$O"
if [ "$(ls "$D" | wc -l)" -lt 24 ]; then
  ls "$S/images" | awk 'NR%22==1' | head -24 | while read -r f; do ln -sf "$PWD/$S/images/$f" "$D/$f"; done
fi
for prec in fp32 bf16; do
  envs/mapa/bin/python -W ignore deploy/recon.py --images "$D" --out "$O/recon_mapanything_apache_$prec" \
    --model mapanything_apache --precision $prec --max-views 24 2>&1 | grep -v -i warn | tail -16
done
envs/spatiallm/bin/python -W ignore deploy/layout.py --points "$O/recon_mapanything_apache_fp32/points.ply" \
  --cameras "$O/recon_mapanything_apache_fp32/cameras.json" --out "$O/layout_from_photos" --fit $FIT 2>&1 \
  | grep -v -E "attention mask|pad_token_id|Warning" | tail -30
envs/spatiallm/bin/python -W ignore deploy/layout.py --points "$S/labeled_mesh.ply" --up z \
  --out "$O/layout_from_gt_scan" --fit $FIT 2>&1 | grep -v -E "attention mask|pad_token_id|Warning" | tail -30
echo demo done
