"""Doors, windows and tall furniture with a local open-vocabulary detector (no API, no cost, Apache-2.0 weights).

    envs/detect/bin/python scripts/detect_local.py --model IDEA-Research/grounding-dino-base --name gdino_base
    envs/plan/bin/python scripts/eval_rooms.py --detector gdino_base

Writes the same box files as the Claude detector, so everything after that is identical.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HOMES, BOXES = ROOT / "data/sim/homes", ROOT / "outputs/plan/boxes"
LABELS = {"door": "door", "doorway": "door", "door frame": "door", "open doorway": "door", "window": "window", "balcony door": "window", "wardrobe": "tall_furniture", "refrigerator": "tall_furniture",
          "tall cabinet": "tall_furniture", "bookshelf": "tall_furniture"}


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def clean(raw, w, h, thr):
    """Threshold per kind, then keep the best of overlapping boxes."""
    raw = sorted((r for r in raw if r["score"] >= thr[r["kind"]] and r["box"][2] - r["box"][0] > 8 and r["box"][3] - r["box"][1] > 30), key=lambda r: -r["score"])
    keep = []
    for r in raw:
        if r["box"][2] - r["box"][0] > 0.95 * w and r["box"][3] - r["box"][1] > 0.95 * h:
            continue
        if all(iou(r["box"], k["box"]) < 0.5 for k in keep):
            keep.append(r)
    return keep


class Detector:
    def __init__(self, model, device, dtype=torch.float32):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.p = AutoProcessor.from_pretrained(model)
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(model, dtype=dtype).to(device).eval()
        self.dev, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, images, floor=0.12):
        out = []
        for im in images:
            x = self.p(images=im, text=[list(LABELS)], return_tensors="pt").to(self.dev)
            x["pixel_values"] = x["pixel_values"].to(self.dtype)
            y = self.m(**x)
            r = self.p.post_process_grounded_object_detection(y, threshold=floor, target_sizes=[(im.height, im.width)])[0]
            names = r.get("text_labels", r["labels"])
            o = []
            for s, l, b in zip(r["scores"].tolist(), names, r["boxes"].tolist()):
                kind = LABELS.get(l) or next((v for k, v in LABELS.items() if k in str(l)), None)
                if kind:
                    o.append(dict(kind=kind, box=[max(b[0], 0), max(b[1], 0), min(b[2], im.width), min(b[3], im.height)], score=s))
            out.append(o)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--name", default="gdino_base")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--only")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--jobs", type=Path, help="instead of the simulated homes: a jobs file of scripts/recon_batch.py; boxes go to boxes/<prefix>_<name>/<folder>.json")
    ap.add_argument("--prefix", default="laser")
    ap.add_argument("--door", type=float, default=0.35)
    ap.add_argument("--window", type=float, default=0.35)
    ap.add_argument("--tall", type=float, default=0.35)
    a = ap.parse_args()
    raw_dir, dst = BOXES / f"{a.name}_raw", BOXES / a.name
    raw_dir.mkdir(parents=True, exist_ok=True), dst.mkdir(parents=True, exist_ok=True)
    D, n, tt = None, 0, 0.0
    thr = {"door": a.door, "window": a.window, "tall_furniture": a.tall}
    if a.jobs:
        import numpy as np

        D = Detector(a.model, a.device, getattr(torch, a.dtype))
        dst = BOXES / f"{a.prefix}_{a.name}"
        dst.mkdir(parents=True, exist_ok=True)
        for j in json.loads(a.jobs.read_text()):
            v = Path(j["out"]) / "views.npz"
            if not v.exists():
                continue
            ims = [Image.open(Path(j["images"]) / str(x)).convert("RGB") for x in np.load(v)["names"]]
            t = time.time()
            res = D(ims)
            w, h = ims[0].size
            boxes = [dict(photo=i, kind=b["kind"], box=b["box"], left=b["box"][0] > 4, right=b["box"][2] < w - 4, score=b["score"]) for i, o in enumerate(res) for b in clean(o, w, h, thr)]
            name = Path(j["out"]).parent.name
            (dst / f"{name}.json").write_text(json.dumps({"boxes": boxes, "info": {"sec": time.time() - t, "usd": 0.0, "photos": len(ims)}}))
            print(name, len(ims), "photos", len(boxes), "boxes", f"{time.time() - t:.1f} s")
        return
    for h in sorted(HOMES.iterdir()):
        if not (h / "scene.json").exists() or not (a.split == "all" or f"_{a.split}_" in h.name) or (a.only and not any(h.name.startswith(x) for x in a.only.split(","))):
            continue
        for r in sorted(p for p in h.iterdir() if p.is_dir()):
            views = ROOT / "outputs/plan/sim" / h.name / r.name / "ar/views.npz"
            if not views.exists():
                continue
            f = raw_dir / f"{h.name}_{r.name}.json"
            if not f.exists():
                import numpy as np

                names = [str(x) for x in np.load(views)["names"]]
                ims = [Image.open(r / x).convert("RGB") for x in names]
                if D is None:
                    D = Detector(a.model, a.device, getattr(torch, a.dtype))
                    D(ims[:1])  # warm up
                t = time.time()
                res = D(ims)
                sec = time.time() - t
                f.write_text(json.dumps({"boxes": res, "sec": sec, "size": ims[0].size}))
                n, tt = n + len(ims), tt + sec
                print(f"{h.name}/{r.name} {len(ims)} photos {sec:.1f} s", file=sys.stderr)
            d = json.loads(f.read_text())
            w, hh = d["size"]
            boxes = [dict(photo=i, kind=b["kind"], box=b["box"], left=b["box"][0] > 4, right=b["box"][2] < w - 4, score=b["score"]) for i, o in enumerate(d["boxes"]) for b in clean(o, w, hh, thr)]
            (dst / f"{h.name}_{r.name}.json").write_text(json.dumps({"boxes": boxes, "info": {"sec": d["sec"], "usd": 0.0, "photos": len(d["boxes"])}}))
    if n:
        print(f"{a.name}: {tt / n:.2f} s per photo on {a.device}")


if __name__ == "__main__":
    main()
