"""Pre-download all model weights into the standard Hugging Face cache (~/.cache/huggingface/hub).

After this finishes, every runner can be used fully offline (HF_HUB_OFFLINE=1).
Delete a model later with:  hf cache delete   (or rm -rf ~/.cache/huggingface/hub/models--<org>--<name>)

Gated repos (VGGT-1B-Commercial, vggt-omega) need a Hugging Face account + manual approval, so they are
not downloaded here; facebook/VGGT-1B (CC-BY-NC, same architecture) is used instead.
"""

import sys
import time

from huggingface_hub import snapshot_download

WEIGHTS = {
    # repo_id: allow_patterns (None = everything)
    "facebook/VGGT-1B": ["*.json", "model.safetensors"],
    "facebook/map-anything": None,
    "facebook/map-anything-apache": None,
    "depth-anything/DA3-GIANT-1.1": None,
    "depth-anything/DA3NESTED-GIANT-LARGE-1.1": None,
    "depth-anything/DA3-LARGE-1.1": None,
    "tencent/HunyuanWorld-Mirror": None,
    "lhjiang/anysplat": None,
    "yyfz233/Pi3": None,
    "manycore-research/SpatialLM1.1-Qwen-0.5B": None,
    "manycore-research/SpatialLM-Llama-1B": None,
    "IDEA-Research/grounding-dino-base": None,  # offline doors / windows of deploy/photos_to_plan.py (Apache-2.0)
}

def fetch(rid, pats, tries=20):
    # Anonymous HF access is rate limited (500 API calls / 5 min); back off and retry on 429.
    for i in range(tries):
        try:
            return snapshot_download(rid, allow_patterns=pats, max_workers=4)
        except Exception as e:  # noqa: BLE001
            if "429" not in str(e) or i == tries - 1:
                raise
            print(f"    rate limited, sleeping 90s ({i + 1}/{tries})", flush=True)
            time.sleep(90)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for rid, pats in WEIGHTS.items():
        if only and rid not in only:
            continue
        print("==>", rid, flush=True)
        print("   ", fetch(rid, pats), flush=True)
    print("done")
