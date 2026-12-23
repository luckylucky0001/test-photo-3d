"""Doors, windows and tall furniture with a local open-vocabulary detector: no API, no cost, Apache-2.0 weights."""

import torch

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
    def __init__(self, model, device, dtype=torch.float32, short=None):
        """short: photos are resized to this many pixels on the short side (default of the model: 800)."""
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.p = AutoProcessor.from_pretrained(model)
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(model, dtype=dtype).to(device).eval()
        self.dev, self.dtype = device, dtype
        self.kw = dict(size={"shortest_edge": short, "longest_edge": 1333}) if short else {}

    @torch.no_grad()
    def __call__(self, images, floor=0.12):
        out = []
        for im in images:
            x = self.p(images=im, text=[list(LABELS)], return_tensors="pt", **self.kw).to(self.dev)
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
