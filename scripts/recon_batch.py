"""Reconstruct many photo sets with one loaded MapAnything-Apache (saves the 12 s load per room). Foreground, offline.

    envs/mapa/bin/python scripts/recon_batch.py --jobs jobs.json
jobs.json: [{"images": dir, "out": dir, "views": 16, "cameras": "ar.json" or null}, ...]; finished outputs are skipped.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from deploy.recon import IMG_EXT, load_ar_cameras, load_model, reconstruct, save_views  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--conf-percentile", type=float, default=20)
    a = ap.parse_args()
    jobs = [j for j in json.loads(Path(a.jobs).read_text()) if not (Path(j["out"]) / "views.npz").exists()]
    if not jobs:
        return
    dev = torch.device("mps")
    model, norm = load_model("mapanything_apache", dev)
    for j in jobs:
        paths = sorted(str(f) for f in Path(j["images"]).iterdir() if f.suffix.lower() in IMG_EXT)
        if len(paths) > j["views"]:
            paths = [paths[i] for i in np.linspace(0, len(paths) - 1, j["views"]).round().astype(int)]
        ar = load_ar_cameras(j["cameras"], paths) if j.get("cameras") else None
        t = time.time()
        try:
            views, sec, align = reconstruct(model, norm, paths, "mapanything_apache", dev, a.precision, True, ar, j.get("pad", True))
        except Exception as e:  # noqa: BLE001
            print("FAILED", j["out"], repr(e)[:300], flush=True)
            continue
        out = Path(j["out"])
        out.mkdir(parents=True, exist_ok=True)
        save_views(out / "views.npz", paths, views, a.conf_percentile)
        (out / "meta.json").write_text(json.dumps({"photos": len(paths), "inference_s": round(sec, 2), "ar_alignment": align,
                                                   "precision": a.precision}))
        torch.mps.empty_cache()
        print(f"{out} {len(paths)} photos {sec:.1f}s (total {time.time() - t:.1f}s) {align}", flush=True)


if __name__ == "__main__":
    main()
