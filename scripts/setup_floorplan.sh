#!/bin/bash
# Only what photos -> floor plan needs (models and libraries that may be used commercially), without the benchmark models.
# Everything stays in this folder + ~/.cache/huggingface; no sudo, no Homebrew, nothing that starts at boot.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -x .tools/bin/uv ] || { /usr/bin/python3 -m venv .tools && .tools/bin/pip install -q uv huggingface_hub; }
UV=.tools/bin/uv
M=third_party/map-anything
[ -d "$M/.git" ] || git clone -q https://github.com/facebookresearch/map-anything.git "$M"
git -C "$M" checkout -q b9e220cd778b8559e8a868a553bc6890e684ae94
git -C "$M" apply --check ../../patches/map-anything.patch 2>/dev/null && git -C "$M" apply ../../patches/map-anything.patch

ENV=${1:-envs/mapa}
[ -x "$ENV/bin/python" ] || $UV venv -q --python 3.12 "$ENV"
$UV pip install -q --python "$ENV/bin/python" -r requirements/mapa.lock.txt
$UV pip install -q --python "$ENV/bin/python" --no-deps -e "$M"
.tools/bin/python scripts/download_weights.py facebook/map-anything-apache IDEA-Research/grounding-dino-base  # about 6 GB; DINOv2 code (torch hub) is fetched on the first run
echo "ready:  $ENV/bin/python deploy/photos_to_plan.py --home examples/home_3b2b --out outputs/example"
