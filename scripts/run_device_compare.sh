#!/bin/bash
# Apple GPU (MPS) vs CPU-only for the recommended pipeline, nothing else running:
#   8 photos (ScanNet++ 95b9971d01) -> MapAnything-Apache (fp32) -> SpatialLM1.1-Qwen-0.5B (+ sofa fit check)
# Extra recon args per config as key=value, e.g. CONFIGS="mpsbf16:mps:0:precision=bf16".
# CPU is swept over thread counts (torch defaults to only 2 threads on M6: 2 Super + 4 Performance + 6 Efficiency cores).
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
S=data/mapa_bench/scannetppv2/95b9971d01
D8=data/demo/95b9971d01_8; O=results/demo_95b9971d01/device_compare; mkdir -p "$D8" "$O"
if [ "$(ls "$D8" | wc -l)" -lt 8 ]; then
  ls "$S/images" | awk 'NR%66==1' | head -8 | while read -r f; do ln -sf "$PWD/$S/images/$f" "$D8/$f"; done
fi
run() {  # tag device threads [extra recon args]
  local tag=$1 dev=$2 thr=$3; shift 3
  echo "=== $(date +%H:%M:%S) $tag"
  /usr/bin/time -l envs/mapa/bin/python -W ignore deploy/recon.py --images "$D8" --out "$O/recon_$tag" \
    --model mapanything_apache --device $dev --threads $thr --max-views 8 --repeat 2 --precision fp32 "$@" > "$O/recon_$tag.log" 2>&1 \
    || echo "FAILED recon $tag"
  /usr/bin/time -l envs/spatiallm/bin/python -W ignore deploy/layout.py --points "$O/recon_$tag/points.ply" \
    --cameras "$O/recon_$tag/cameras.json" --out "$O/layout_$tag" --device $dev --threads $thr --fit 2.0x0.9x0.85 \
    > "$O/layout_$tag.log" 2>&1 || echo "FAILED layout $tag"
  python3 - "$O" "$tag" <<'PY'
import json, re, sys
O, tag = sys.argv[1], sys.argv[2]
m = json.load(open(f"{O}/recon_{tag}/meta.json"))
t = json.load(open(f"{O}/layout_{tag}/summary.json"))["timing"]
rss = lambda f: int(re.search(r"(\d+)\s+maximum resident", open(f).read()).group(1)) / 1e9
print(f"  recon : load {m['model_load_s']}s  infer {m['inference_s_all_runs']}s  threads {m['torch_threads']}  "
      f"peak {m['peak_mem_gb']} GB (rss {rss(f'{O}/recon_{tag}.log'):.1f})")
print(f"  layout: load {t['model_load_s']}s  gen {t['layout_s']}s  {t['new_tokens']} tok  {t['tokens_per_s']} tok/s  "
      f"threads {t.get('torch_threads')}  peak {t['peak_mem_gb']} GB")
PY
}
for spec in ${CONFIGS:-mps:mps:0 cpu2:cpu:2 cpu6:cpu:6 cpu12:cpu:12}; do
  IFS=: read -r tag dev thr extra <<< "$spec"
  run "$tag" "$dev" "$thr" ${extra:+--$extra}
done
echo "=== $(date +%H:%M:%S) done"
