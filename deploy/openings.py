"""Doors, passages and windows: boxes in the photos -> positions and widths on the walls of the floor plan.

The boxes come from any detector: Claude (detect_claude) or a local open-vocabulary model (detect_local).
Lifting uses only the camera pose, the intrinsics and the room outline: the ray through the left and the right edge of a
box is cut with the wall it hits, so the width comes out in metres. Boxes of the same opening from several photos are
merged with a median, and an opening needs support from two photos (or one with a clear view).
"""

import numpy as np

KINDS = ("door", "passage", "window", "tall_furniture")
SET_BACK = 0.04  # m. The glass of a window lies behind the wall surface; what is flush or stands out is a picture, a mirror or a cupboard
PROUD = -0.40  # m. A "door" that stands out this far is a wardrobe front, or a real door behind its open leaf: the next room has to confirm it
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

Find every opening in the walls and every tall piece of furniture, in every photo where it can be seen:
- door: an opening with a door frame, whether the door leaf is open, closed or missing. Box the frame opening in the wall, from the outer edge of the left jamb to the outer edge of the right jamb. An open door leaf that swings into the room is not part of the box.
- passage: a doorway-sized gap in a wall without any frame.
- window: a window or glazed balcony door, boxed at its outer frame.
- tall_furniture: a wardrobe, fridge, tall cabinet or shelf unit that is higher than a person's chest and hides the wall behind it. Box the whole piece.

Do not report low furniture, pictures, mirrors, or corners where the room simply continues around a wall.
Give the boxes in absolute pixels of that photo (x to the right, y down). Set left_edge_visible or right_edge_visible to false when that side is cut off by the photo border or hidden behind something. The same opening usually appears in several photos: report it in each of them."""


def detect_claude(photos, model="claude-haiku-5-5", effort="low", purpose="openings", group=0):
    """photos: list of PIL images of one size -> (list of boxes, info). group: photos per call (0 = all in one call);
    the calls of a room run in parallel, so small groups answer sooner."""
    from concurrent.futures import ThreadPoolExecutor

    from deploy.claude_vision import ask, image_block

    w, h = photos[0].size

    def call(idx):
        content = []
        for i, k in enumerate(idx):
            content += [{"type": "text", "text": f"Photo {i}:"}, image_block(photos[k])]
        content.append({"type": "text", "text": PROMPT.format(n=len(idx), last=len(idx) - 1, w=w, h=h)})
        r, info = ask(content, SCHEMA, model=model, effort=effort, purpose=purpose)
        out = []
        for o in (r or {}).get("openings", []):
            if 0 <= o["photo"] < len(idx) and o["x1"] - o["x0"] > 5:
                out.append(dict(photo=idx[o["photo"]], kind=o["kind"], box=[max(o["x0"], 0), max(o["y0"], 0), min(o["x1"], w), min(o["y1"], h)],
                                left=o["left_edge_visible"] and o["x0"] > 4, right=o["right_edge_visible"] and o["x1"] < w - 4, score=1.0))
        return out, info

    n = len(photos)
    parts = [list(range(n))] if group <= 0 else [list(range(i, min(i + group, n))) for i in range(0, n, group)]
    with ThreadPoolExecutor(len(parts)) as ex:
        res = list(ex.map(call, parts))
    infos = [i for _, i in res]
    info = {**infos[0], "in": sum(i["in"] for i in infos), "out": sum(i["out"] for i in infos), "usd": sum(i["usd"] for i in infos),
            "sec": max(i["sec"] for i in infos), "calls": len(infos), "failed": sum(i["stop"] != "end_turn" for i in infos)}
    return [b for bs, _ in res for b in bs], info


class Views:
    """Pixel access to the fused geometry: depth of the model on the true rays, scales and poses from deploy/fuse.py."""

    def __init__(self, npz, poses, scales, K_photo):
        d = np.load(npz)
        self.K, self.A, self.Kp = d["K_true"], poses, [np.asarray(k, float) for k in K_photo]
        pts, keep, c2w = d["pts"], d["keep"], d["cam2world"]
        self.z = np.stack([np.where(keep[v], (pts[v] - c2w[v][:3, 3]) @ c2w[v][:3, 2], np.nan) * scales[v] for v in range(len(pts))])
        self.shape = pts.shape[1:3]

    def ray(self, v, u, w):
        k = self.Kp[v]
        d = np.stack([(np.asarray(u, float) - k[0, 2]) / k[0, 0], (np.asarray(w, float) - k[1, 2]) / k[1, 1], np.ones(np.shape(u))], -1)
        return d @ self.A[v][:3, :3].T

    def points(self, v, u, w):
        """Photo pixels -> world points (NaN where the depth is missing or on a depth edge)."""
        k, kp = self.K[v], self.Kp[v]
        x = (np.asarray(u, float) - kp[0, 2]) / kp[0, 0] * k[0, 0] + k[0, 2]
        y = (np.asarray(w, float) - kp[1, 2]) / kp[1, 1] * k[1, 1] + k[1, 2]
        i, j = np.floor(y).astype(int), np.floor(x).astype(int)
        ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        z = np.full(np.shape(u), np.nan)
        z[ok] = self.z[v][i[ok], j[ok]]
        return self.A[v][:3, 3] + self.ray(v, u, w) * z[..., None]


def frames(boxes, views, scale=1.0, tol=0.04):
    """Boxes -> openings in space without knowing the outline: the wall plane is fitted to the depth just outside the
    left, right and upper edge of the box, then the edge rays are cut with that plane. One segment per box."""
    out = []
    for b in boxes:
        if b["kind"] == "tall_furniture":
            continue
        v = b["photo"]
        x0, y0, x1, y1 = np.array(b["box"], float) * scale
        W, H = 2 * views.Kp[v][0, 2], 2 * views.Kp[v][1, 2]
        px = W / 768
        ym = np.linspace(y0 + 0.1 * (y1 - y0), min(y1, H) - 0.15 * (y1 - y0), 28)
        off = np.arange(5, 19, 2.0) * px
        bands = {}
        if b["left"]:
            bands["left"] = np.meshgrid(x0 - off, ym)
        if b["right"]:
            bands["right"] = np.meshgrid(x1 + off, ym)
        if y0 > 14 * px:
            bands["top"] = np.meshgrid(np.linspace(x0 + 0.05 * (x1 - x0), x1 - 0.05 * (x1 - x0), 28), y0 - off)
        Q, tag = [], []
        for name, (u, w) in bands.items():
            q = views.points(v, u.ravel(), w.ravel())
            q = q[np.isfinite(q).all(1)]
            Q.append(q)
            tag += [name] * len(q)
        if not Q or sum(map(len, Q)) < 30:
            continue
        Q, tag = np.concatenate(Q)[:, :2], np.array(tag)
        c = views.A[v][:2, 3]
        rng = np.random.default_rng(0)
        i, j = rng.integers(0, len(Q), (2, 400))
        e = Q[j] - Q[i]
        L = np.linalg.norm(e, axis=1)
        k = L > 0.10
        if not k.any():
            continue
        n = np.c_[e[k, 1], -e[k, 0]] / L[k, None]
        o = (n * Q[i[k]]).sum(1)
        near = np.abs(n @ Q.T - o[:, None]) < tol
        # every band counts equally: a wall that carries both jambs beats a side wall that fills one band
        sc = sum(near[:, tag == t].mean(1) for t in set(tag))
        m = near[int(np.argmax(sc))]
        if m.sum() < 25:
            continue
        ctr = Q[m].mean(0)
        _, S, Vt = np.linalg.svd(Q[m] - ctr)
        t = Vt[0]
        nn = np.array([t[1], -t[0]])
        if (c - ctr) @ nn < 0:
            nn = -nn
        dist = (c - ctr) @ nn
        ends, cosi = [], []
        for x in (x0, x1):
            r = views.ray(v, x, (y0 + min(y1, H)) / 2)[:2]
            r = r / np.linalg.norm(r)
            den = -(r @ nn)
            ends.append(c + r * dist / den if den > 0.05 else np.full(2, np.nan)), cosi.append(den)
        if not np.isfinite(ends).all() or min(cosi) < 0.12:
            continue
        w = np.linalg.norm(ends[1] - ends[0])
        rt = np.stack([views.ray(v, (x0 + x1) / 2, y) for y in (y0, y1)])
        s = dist / np.maximum(-(rt[:, :2] @ nn), 1e-3)
        top, bot = views.A[v][2, 3] + rt[:, 2] * s
        sup = {k2: float(m[tag == k2].mean()) for k2 in set(tag)}
        q = min(cosi) * min(1.0, 2.0 / max(dist, 0.5)) * min(sum(sup.values()), 2.0) / 2
        # how far the inside of the box lies behind (+) or in front of (-) the wall
        g = np.meshgrid(np.linspace(x0 + 0.15 * (x1 - x0), x1 - 0.15 * (x1 - x0), 24), np.linspace(y0 + 0.15 * (min(y1, H) - y0), min(y1, H) - 0.15 * (min(y1, H) - y0), 24))
        r = (ctr - views.points(v, g[0].ravel(), g[1].ravel())[:, :2]) @ nn
        r = r[np.isfinite(r)]
        depth = [float(np.median(r)), float(np.percentile(r, 75))] if len(r) else [np.inf, np.inf]
        if 0.35 < w < 6 and dist > 0.2:
            out.append(dict(depth=depth, kind=b["kind"], photo=v, p0=ends[0], p1=ends[1], n=nn, lo_ok=b["left"], hi_ok=b["right"], q=float(q), top=float(top), bottom=float(bot)))
    return out


def merge_frames(obs, ang=12.0, off=0.18):
    """Observations of one opening from several photos -> one segment (p0, p1 seen from inside: left to right)."""
    rest, out = sorted(obs, key=lambda o: -o["q"] * (o["lo_ok"] + o["hi_ok"] + 0.1)), []
    while rest:
        s = rest[0]
        t = np.array([-s["n"][1], s["n"][0]])
        iv = lambda o: sorted((o["p0"] @ t, o["p1"] @ t))  # noqa: E731
        a = iv(s)

        def same(o):
            b = iv(o)
            return (o["n"] @ s["n"] > np.cos(np.radians(ang)) and abs(((o["p0"] + o["p1"]) / 2 - s["p0"]) @ s["n"]) < off
                    and min(a[1], b[1]) - max(a[0], b[0]) > 0.5 * min(a[1] - a[0], b[1] - b[0]))

        g = [o for o in rest if same(o)]
        rest = [o for o in rest if not any(o is x for x in g)]
        w = [o["q"] for o in g]
        o0 = _wmedian([(o["p0"] + o["p1"]) @ s["n"] / 2 for o in g], w)
        n = sum(o["q"] * o["n"] for o in g)
        n = n / np.linalg.norm(n)
        flip = [(o["p0"] @ t) > (o["p1"] @ t) for o in g]
        lo = [((o["p1"] if f else o["p0"]) @ t, o["q"]) for o, f in zip(g, flip) if (o["hi_ok"] if f else o["lo_ok"])]
        hi = [((o["p0"] if f else o["p1"]) @ t, o["q"]) for o, f in zip(g, flip) if (o["lo_ok"] if f else o["hi_ok"])]
        full = bool(lo) and bool(hi)
        lo = _wmedian(*zip(*lo)) if lo else min(iv(o)[0] for o in g)
        hi = _wmedian(*zip(*hi)) if hi else max(iv(o)[1] for o in g)
        if hi - lo < 0.4:
            continue
        kinds = {}
        for o in g:
            kinds[o["kind"]] = kinds.get(o["kind"], 0) + o["q"]
        kind = max(kinds, key=kinds.get)
        d50, d75 = (_wmedian([o["depth"][i] for o in g], w) for i in (0, 1))
        out.append(dict(flat=bool(d50 < SET_BACK if kind == "window" else d75 < PROUD), kind=kind, p0=s["n"] * o0 + t * lo, p1=s["n"] * o0 + t * hi, n=s["n"], votes=len({o["photo"] for o in g}), q=float(max(w)), full=full,
                        top=float(np.median([o["top"] for o in g])), bottom=float(np.median([o["bottom"] for o in g]))))
    return out


def on_outline(segs, poly, floor_z=0.0, off=0.25, min_votes=2, q1=0.35):
    """Merged segments -> wall index and interval on the final outline."""
    poly = np.asarray(poly, float)
    A, B = poly, np.roll(poly, -1, 0)
    L = np.linalg.norm(B - A, axis=1)
    t = (B - A) / np.maximum(L, 1e-9)[:, None]
    sgn = np.sign(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
    out = []
    for s in segs:
        if s["votes"] < min_votes and not (s["full"] and s["q"] > q1):
            continue
        best = None
        for w in range(len(poly)):
            n = np.array([-t[w][1], t[w][0]]) * sgn  # inward
            if n @ s["n"] < 0.94:
                continue
            d = abs(((s["p0"] + s["p1"]) / 2 - A[w]) @ n)
            lo, hi = sorted(((s["p0"] - A[w]) @ t[w], (s["p1"] - A[w]) @ t[w]))
            c = min(hi, L[w]) - max(lo, 0)
            if d < off and c > 0.5 * (hi - lo) and c > 0.35 and (best is None or c - d > best[0]):
                best = (c - d, w, max(lo, 0.0), min(hi, float(L[w])))
        if best:
            out.append(dict(wall=int(best[1]), start=float(best[2]), end=float(best[3]), kind=s["kind"], votes=s["votes"], flat=s["flat"], top=s["top"] - floor_z, bottom=s["bottom"] - floor_z))
    out.sort(key=lambda o: -o["votes"])
    keep = []
    for o in out:  # the same opening twice (two parallel lines)
        if all(o["wall"] != k["wall"] or min(o["end"], k["end"]) - max(o["start"], k["start"]) < 0.4 * min(o["end"] - o["start"], k["end"] - k["start"]) for k in keep):
            keep.append(o)
    return keep


def inner(seg, cams, back=0.35):
    """True when photos of this room were taken on both sides of the opening: then it lies inside the room."""
    c = np.asarray(cams)[:, :2]
    t = np.array([-seg["n"][1], seg["n"][0]])
    lo, hi = sorted((seg["p0"] @ t, seg["p1"] @ t))
    h = (c - seg["p0"]) @ seg["n"]
    front, behind = c[h > 0.1], c[h < -back]
    k = 0
    for q in behind:
        d = front - q
        s = (seg["p0"] - q) @ seg["n"] / np.maximum(d @ seg["n"], 1e-6)
        x = (q + d * s[:, None]) @ t
        k += bool(((x > lo) & (x < hi)).any())
    return k >= 1


def point_flags(X, V, boxes, segs_obs, views, scale=1.0, share=0.4):
    """Per fused point: 1 = on tall furniture (most photos that see the point show it inside such a box),
    2 = seen through a door or window (behind its wall), 0 = neither."""
    f = np.zeros(len(X), np.uint8)
    tall = {}
    for b in boxes:
        if b["kind"] == "tall_furniture":
            tall.setdefault(b["photo"], []).append(np.array(b["box"], float) * scale)
    if tall:
        vis, hit = np.zeros(len(X), np.float32), np.zeros(len(X), np.float32)
        for v in range(len(views.A)):
            q = (X - views.A[v][:3, 3]) @ views.A[v][:3, :3]
            i = np.flatnonzero(q[:, 2] > 0.2)
            q = q[i]
            x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
            k = views.K[v]
            c, r = np.floor(x * k[0, 0] + k[0, 2]).astype(int), np.floor(y * k[1, 1] + k[1, 2]).astype(int)
            ok = (r >= 0) & (r < views.shape[0]) & (c >= 0) & (c < views.shape[1])
            i, q, x, y = i[ok], q[ok], x[ok], y[ok]
            z = views.z[v][r[ok], c[ok]]
            m = np.abs(z - q[:, 2]) < 0.04 * q[:, 2] + 0.03
            i, x, y = i[m], x[m], y[m]
            vis[i] += 1
            k = views.Kp[v]
            u, w = x * k[0, 0] + k[0, 2], y * k[1, 1] + k[1, 2]
            inb = np.zeros(len(i), bool)
            for x0, y0, x1, y1 in tall.get(v, []):
                inb |= (u > x0 - 3) & (u < x1 + 3) & (w > y0 - 3) & (w < y1)
            hit[i] += inb
        f[hit > share * np.maximum(vis, 1)] = 1
    for o in segs_obs:
        i = np.flatnonzero(V == o["photo"])
        c = views.A[o["photo"]][:2, 3]
        d = X[i, :2] - c
        den = d @ -o["n"]
        dist = (c - o["p0"]) @ o["n"]
        beyond = den > dist + 0.12
        h = c + d * (dist / np.maximum(den, 1e-6))[:, None]
        t = np.array([-o["n"][1], o["n"][0]])
        lo, hi = sorted((o["p0"] @ t, o["p1"] @ t))
        s = h @ t
        f[i[beyond & (s > lo - 0.05) & (s < hi + 0.05)]] = 2
    return f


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
        if b["kind"] == "tall_furniture":
            continue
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
