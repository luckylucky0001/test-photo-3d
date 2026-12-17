#!/bin/bash
# Rerun every MapAnything benchmark number with images-only inputs (the first run fed it GT intrinsics + depth by
# mistake, see results/dense_n_view_mapa_gt_inputs/README.md), plus images + GT intrinsics as a separate variant.
# Foreground only, serial GPU jobs, exits when done.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY NO_PROXY="" no_proxy=""
mkdir -p logs
B="envs/mapa/bin/python -W ignore bench/dense_n_view_mps.py"
run() {  # name, expected summary, args...
  local name=$1 out=$2; shift 2
  if [ -f "$out" ]; then echo "skip $name"; return; fi
  echo "=== $(date '+%H:%M:%S') $name"
  $B "$@" > "logs/rerun_$name.log" 2>&1 || echo "FAILED $name"
}
for m in mapanything_apache mapanything; do
  run "${m}_8v" results/dense_n_view/$m/8v/summary.json --model $m --num-views 8 --sets-per-scene 5
done
run "mapanything_apache_8v_calib" results/dense_n_view_calib/mapanything_apache/8v/summary.json \
  --model mapanything_apache --num-views 8 --sets-per-scene 5 --mapa-inputs calib --tag calib
for m in mapanything_apache mapanything; do
  run "${m}_4v" results/dense_n_view/$m/4v/summary.json --model $m --num-views 4 --sets-per-scene 5
done
run "mapanything_apache_fov85" results/dense_n_view_fov85/mapanything_apache/8v/summary.json \
  --model mapanything_apache --num-views 8 --datasets scannetppv2 --sets-per-scene 5 --fov-crop 85 --tag fov85
for prec in fp32 bf16; do
  for m in mapanything_apache mapanything; do
    run "${m}_speed_$prec" results/dense_n_view_speed_$prec/$m/8v/summary.json --model $m --num-views 8 \
      --datasets scannetppv2 --sets-per-scene 2 --precision $prec --tag speed_$prec
  done
done
run "mapanything_apache_bf16_eth3d" results/dense_n_view_bf16_eth3d/mapanything_apache/8v/summary.json \
  --model mapanything_apache --num-views 8 --datasets eth3d --sets-per-scene 5 --precision bf16 --tag bf16_eth3d
echo "=== $(date '+%H:%M:%S') rerun done"
