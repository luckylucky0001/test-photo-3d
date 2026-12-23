"""Doors, passages and windows: boxes in the photos -> positions and widths on the walls of the floor plan.

The boxes come from any detector: Claude (detect_claude) or a local open-vocabulary model (detect_local).
Lifting uses only the camera pose, the intrinsics and the room outline: the ray through the left and the right edge of a
box is cut with the wall it hits, so the width comes out in metres. Boxes of the same opening from several photos are
merged with a median, and an opening needs support from two photos (or one with a clear view).
"""

import numpy as np

KINDS = ("door", "passage", "window")
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["openings"],
    "properties": {"openings": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["photo", "kind", "x0", "y0", "x1", "y1", "left_edge_visible", "right_edge_visible"],
        "properties": {
            "photo": {"type": "integer"}, "kind": {"type": "string", "enum": list(KINDS)},
            "x0": {"type": "integer"}, "y0": {"type": "integer"}, "x1": {"type": "integer"}, "y1": {"type": "integer"},
            "left_edge_visible": {"type": "boolean"}, "right_edge_visible": {"type": "boolean"}}}}}}
PROMPT = """These are {n} photos of one room, numbered 0 to {last}, each {w} x {h} pixels.

Find every opening in the walls, in every photo where it can be seen:
- door: an opening with a door frame, whether the door leaf is open, closed or missing. Box the frame opening in the wall, from the outer edge of the left jamb to the outer edge of the right jamb. An open door leaf that swings into the room is not part of the box.
- passage: a doorway-sized gap in a wall without any frame.
- window: a window or glazed balcony door, boxed at its outer frame.

Do not report wardrobes, cupboards, fridges, shelves, pictures, mirrors, or corners where the room simply continues around a wall.
Give the boxes in absolute pixels of that photo (x to the right, y down). Set left_edge_visible or right_edge_visible to false when that side is cut off by the photo border or hidden behind something. The same opening usually appears in several photos: report it in each of them."""


def detect_claude(photos, model="claude-haiku-5-5", effort="low", purpose="openings"):
    """photos: list of PIL images of one size -> (list of boxes, info)."""
    from deploy.claude_vision import ask, image_block

    w, h = photos[0].size
    content = []
    for i, p in enumerate(photos):
        content += [{"type": "text", "text": f"Photo {i}:"}, image_block(p)]
    content.append({"type": "text", "text": PROMPT.format(n=len(photos), last=len(photos) - 1, w=w, h=h)})
    r, info = ask(content, SCHEMA, model=model, effort=effort, purpose=purpose)
    out = []
    for o in (r or {}).get("openings", []):
        if 0 <= o["photo"] < len(photos) and o["x1"] - o["x0"] > 5:
            out.append(dict(photo=o["photo"], kind=o["kind"], box=[max(o["x0"], 0), max(o["y0"], 0), min(o["x1"], w), min(o["y1"], h)],
                            left=o["left_edge_visible"] and o["x0"] > 4, right=o["right_edge_visible"] and o["x1"] < w - 4, score=1.0))
    return out, info


def _ray2d(K, M, u, v):
    """Pixel -> ray direction in the plan (x, y) and its slope dz per metre of horizontal travel."""
    d = M[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    L = np.hypot(d[0], d[1])
    return d[:2] / L, d[2] / L


def _hits(poly, p, d):
    """Crossings of the ray p + t d with the outline, nearest first: (t, wall index, position along that wall)."""
    A, B = poly, np.roll(poly, -1, 0)
    e = B - A
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    w = A - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
        s = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
    L = np.linalg.norm(e, axis=1)
    ok = (t > 0.05) & (s >= -0.02) & (s <= 1.02) & (np.abs(den) > 1e-9)
    return sorted((t[i], int(i), float(np.clip(s[i], 0, 1) * L[i])) for i in np.flatnonzero(ok))


def lift(boxes, K, c2w, poly, floor_z=0.0, ceil_z=2.6, z_shift=0.0, scale=1.0):
    """boxes + cameras (plan frame) + outline -> intervals on walls. scale: box pixels -> pixels of K."""
    poly = np.asarray(poly, float)
    A, B = poly, np.roll(poly, -1, 0)
    L = np.linalg.norm(B - A, axis=1)
    out = []
    for b in boxes:
        k, M = K[b["photo"]], c2w[b["photo"]]
        x0, y0, x1, y1 = np.array(b["box"], float) * scale
        p = M[:2, 3]
        ym = np.clip((y0 + y1) / 2, 0, None)
        ds = [_ray2d(k, M, x, ym) for x in (x0 + 0.25 * (x1 - x0), (x0 + x1) / 2, x0 + 0.75 * (x1 - x0))]
        votes = [h[0][1] for d, _ in ds if (h := _hits(poly, p, d))]
        if not votes:
            continue
        w = max(set(votes), key=votes.count)
        n = (B[w] - A[w]) / max(L[w], 1e-9)
        nn = np.array([-n[1], n[0]])
        dist = abs((p - A[w]) @ nn)
        iv, angs = [], []
        for x in (x0, x1):
            d, _ = _ray2d(k, M, x, ym)
            den = d @ nn
            t = ((A[w] - p) @ nn) / den if abs(den) > 1e-6 else np.inf
            iv.append((p + t * d - A[w]) @ n if 0 < t < 60 else np.nan)
            angs.append(abs(den))
        if not np.isfinite(iv).all() or dist < 0.25:
            continue
        flip = iv[0] > iv[1]
        vis = (b["right"], b["left"]) if flip else (b["left"], b["right"])
        lo, hi = min(iv), max(iv)
        d, sl = _ray2d(k, M, (x0 + x1) / 2, y0)
        t = ((A[w] - p) @ nn) / (d @ nn) if abs(d @ nn) > 1e-6 else np.nan
        top = M[2, 3] + t * sl
        d, sl = _ray2d(k, M, (x0 + x1) / 2, y1)
        bot = M[2, 3] + t * sl
        q = min(angs) * np.clip(1.5 / max(np.hypot(dist, 0), 0.5), 0.3, 1.0)  # frontal and near = precise
        lo_c, hi_c = np.clip(lo, 0, L[w]), np.clip(hi, 0, L[w])
        if hi_c - lo_c < 0.3 or min(angs) < 0.12:
            continue
        out.append(dict(wall=w, lo=float(lo_c), hi=float(hi_c), lo_ok=bool(vis[0]), hi_ok=bool(vis[1]), top=float(top - floor_z), bottom=float(bot - floor_z),
                        kind=b["kind"], photo=b["photo"], q=float(q), score=b.get("score", 1.0)))
    return out


def _wmedian(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def merge(obs, poly, min_votes=2, visible=None):
    """Group overlapping intervals on each wall; robust edges from the photos where that edge is visible."""
    poly = np.asarray(poly, float)
    L = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=1)
    out = []
    for w in sorted({o["wall"] for o in obs}):
        rest = sorted((o for o in obs if o["wall"] == w), key=lambda o: -o["q"] * (o["lo_ok"] + o["hi_ok"] + 0.1))
        while rest:
            s = rest[0]
            g = [o for o in rest if min(o["hi"], s["hi"]) - max(o["lo"], s["lo"]) > 0.5 * min(o["hi"] - o["lo"], s["hi"] - s["lo"])]
            rest = [o for o in rest if not any(o is x for x in g)]
            photos = {o["photo"] for o in g}
            full = any(o["lo_ok"] and o["hi_ok"] and o["q"] > 0.35 for o in g)
            if len(photos) < min_votes and not (min_votes <= 2 and full):
                continue
            lo = [(o["lo"], o["q"]) for o in g if o["lo_ok"]] or [(min(o["lo"] for o in g), 1)]
            hi = [(o["hi"], o["q"]) for o in g if o["hi_ok"]] or [(max(o["hi"] for o in g), 1)]
            a, b = _wmedian(*zip(*lo)), _wmedian(*zip(*hi))
            if b - a < 0.4:
                continue
            kinds = {}
            for o in g:
                kinds[o["kind"]] = kinds.get(o["kind"], 0) + o["q"]
            out.append(dict(wall=int(w), start=max(a, 0.0), end=min(b, float(L[w])), kind=max(kinds, key=kinds.get), votes=len(photos),
                            top=float(np.median([o["top"] for o in g])), bottom=float(np.median([o["bottom"] for o in g]))))
    return out


def segments(openings, poly):
    """Openings as end points in plan coordinates."""
    poly = np.asarray(poly, float)
    out = []
    for o in openings:
        a, b = poly[o["wall"]], poly[(o["wall"] + 1) % len(poly)]
        n = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        out.append({**o, "p0": (a + n * o["start"]).tolist(), "p1": (a + n * o["end"]).tolist(), "width": o["end"] - o["start"]})
    return out
