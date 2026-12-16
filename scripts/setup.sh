#!/bin/bash
# Re-create everything on an Apple Silicon Mac (tested: M6, macOS 27, 32 GB).
#  * no Homebrew / conda / sudo needed; everything lives in this folder + ~/.cache/huggingface (weights)
#  * nothing is registered as a service, login item, launch agent or cron job -> nothing starts at boot
set -euo pipefail
cd "$(dirname "$0")/.."

[ -x .tools/bin/uv ] || { /usr/bin/python3 -m venv .tools && .tools/bin/pip install -q uv huggingface_hub; }
UV=.tools/bin/uv

clone() {  # name url commit
  local d=third_party/$1
  [ -d "$d/.git" ] || git clone -q "$2" "$d"
  git -C "$d" checkout -q "$3"
  if [ -f "patches/$1.patch" ] && git -C "$d" apply --check "../../patches/$1.patch" 2>/dev/null; then
    git -C "$d" apply "../../patches/$1.patch"
  fi
}
clone map-anything        https://github.com/facebookresearch/map-anything.git        b9e220cd778b8559e8a868a553bc6890e684ae94
clone Depth-Anything-3    https://github.com/ByteDance-Seed/Depth-Anything-3.git      3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
clone HunyuanWorld-Mirror https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror.git  6e2833c76825d69afff6d728a277eb94be1da714
clone AnySplat            https://github.com/InternRobotics/AnySplat.git              5f5e208a7dd57d52e43ea0d553a95eab526e8775
clone SpatialLM           https://github.com/manycore-research/SpatialLM.git          8913c44d84a450c53e9340b13317f8cf7144a738

# env 1: reconstruction models (MapAnything, DA3, VGGT, Pi3, WorldMirror, AnySplat) + benchmark
[ -x envs/mapa/bin/python ] || $UV venv -q --python 3.12 envs/mapa
$UV pip install -q --python envs/mapa/bin/python -r requirements/mapa.lock.txt
$UV pip install -q --python envs/mapa/bin/python --no-deps -e third_party/map-anything -e third_party/Depth-Anything-3

# env 2: SpatialLM (needs transformers 4.46; spconv/flash-attn/torch_scatter are replaced by bench/shims)
[ -x envs/spatiallm/bin/python ] || $UV venv -q --python 3.11 envs/spatiallm
$UV pip install -q --python envs/spatiallm/bin/python -r requirements/spatiallm.lock.txt
$UV pip install -q --python envs/spatiallm/bin/python --no-deps -e third_party/SpatialLM

echo "envs ready. Next: .tools/bin/python scripts/download_weights.py  (~42 GB into ~/.cache/huggingface)"
echo "      and   .tools/bin/python scripts/download_benchmark_data.py   (~88 GB into data/)"
