#!/bin/bash
# Runs after the main benchmark, one GPU job at a time (32 GB unified memory is not enough for parallel jobs).
set -u
cd "$(dirname "$0")/.."
# most valuable first, so a run cut short still has the key results
scripts/run_spatiallm_eval.sh > logs/spatiallm_eval.log 2>&1
scripts/run_room_size.sh > logs/room_size.log 2>&1
scripts/run_showcase.sh > logs/showcase.log 2>&1
scripts/run_fit_eval.sh > logs/fit_eval.log 2>&1
# clean speed + precision study: ScanNet++ only, 8 views, 2 sets/scene, fp32 vs bf16 autocast
export HF_HUB_OFFLINE=1 HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
for prec in fp32 bf16; do
  for m in mapanything mapanything_apache da3_nested da3_giant da3_large vggt pi3 worldmirror anysplat; do
    [ -f "results/dense_n_view_speed_$prec/$m/8v/summary.json" ] && continue
    envs/mapa/bin/python -W ignore bench/dense_n_view_mps.py --model $m --num-views 8 --datasets scannetppv2 \
      --sets-per-scene 2 --workers 6 --precision $prec --tag speed_$prec > logs/speed_${m}_$prec.log 2>&1 \
      || echo "FAILED speed $m $prec"
  done
done
scripts/run_demo.sh > logs/demo.log 2>&1
scripts/run_spatiallm_flip.sh > logs/spatiallm_flip.log 2>&1
envs/mapa/bin/python scripts/make_report.py > /dev/null
echo followups done
