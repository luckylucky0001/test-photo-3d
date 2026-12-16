"""Does a piece of furniture fit against a wall?  Pure 2-D floor-plan geometry (numpy + shapely, no model).

Input is the room summary produced by deploy/layout.py (walls / openings / objects in metres, z up, floor at z=0).
For every wall we lay a strip on the floor in front of it, as deep as the furniture (+ clearance), and find the
longest stretch of that strip that is
  * inside the room (floor polygon built from the walls, so L-shaped / multi-room plans work),
  * not covered by another wall, the floor kept free in front of a door (door width wide, 0.6-0.9 m deep, see
    door_clearance_depth; assumed to open into the room),
    a window whose sill is lower than the furniture, or an object that stands on the floor below the furniture's
    height (rotated footprints; hanging, wall-mounted and flat things such as lamps, paintings, carpets and curtains
    are ignored).
The item fits against that wall if the stretch is >= length + 2 x clearance and the wall is tall enough.

v1 (first version of deploy/layout.py) treated any object whose centre was within "0.5 m + its longest side / 2"
of the wall's *infinite line* as blocking and ignored heights, so a 3.5 m cupboard on one wall also "blocked" the
perpendicular wall and ceiling lamps blocked walls; that is why it almost never said "fits".
"""

from __future__ import annotations

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

# never block floor placement (hang on walls / ceiling, lie flat, or are soft and movable)
NON_BLOCKING = {"curtain", "carpet", "floor", "painting", "wall_decoration", "mirror", "illumination", "chandelier",
                "pillow", "cushion", "air_conditioner", "wall_cabinet"}
WALL_EPS = 0.02  # the strip starts 2 cm in front of the wall's centre line
FLOOR_TOL = 0.03  # tolerance when testing "inside the room"


def floor_polygon(walls):
    """Union of the closed faces formed by the wall segments (falls back to the convex hull)."""
    segs = []
    for w in walls:
        a, b = np.array(w["a"], float), np.array(w["b"], float)
        d = b - a
        n = np.linalg.norm(d)
        if n < 1e-6:
            continue
        ext = d / n * 0.05  # close small gaps at corners
        segs.append(LineString([tuple(a - ext), tuple(b + ext)]))
    if not segs:
        return None
    faces = [p for p in polygonize(unary_union(segs)) if p.area > 0.5]
    if faces:
        return unary_union(faces)
    pts = [p for s in segs for p in s.coords]
    return Polygon(pts).convex_hull if len(pts) >= 3 else None


def _frame(w):
    a, b = np.array(w["a"], float), np.array(w["b"], float)
    length = float(np.linalg.norm(b - a))
    u = (b - a) / max(length, 1e-9)
    return a, u, np.array([-u[1], u[0]]), length


def _interior_normal(w, floor):
    """Unit normal of the wall pointing into the room."""
    a, u, n, length = _frame(w)
    mid = a + u * length / 2
    if floor is None:
        return n
    ins = [floor.buffer(FLOOR_TOL).contains(Point(*(mid + s * 0.15 * n))) for s in (1, -1)]
    if ins[0] != ins[1]:
        return n if ins[0] else -n
    c = np.array(floor.centroid.coords[0])  # ambiguous (interior wall): face the larger room part
    return n if np.dot(c - mid, n) >= 0 else -n


def _rect(origin, u, n, s0, s1, d0, d1):
    """Rectangle spanning [s0,s1] along u and [d0,d1] along n from origin."""
    p = lambda s, d: tuple(origin + s * u + d * n)
    return Polygon([p(s0, d0), p(s1, d0), p(s1, d1), p(s0, d1)])


def door_clearance_depth(width):
    """Floor depth kept free in front of a door: a single leaf (<= 1 m) sweeps its own width; wider openings are
    treated as double / sliding doors or open passages (half the width), always 0.6-0.9 m so people can walk through."""
    return float(np.clip(width if width <= 1.0 else width / 2, 0.6, 0.9))


def obstacles(summary, H, floor):
    """Floor-occupying footprints relevant for an item of height H."""
    obs = []
    for ob in summary["objects"]:
        cls = ob["class"].lower().replace(" ", "_")
        cx, cy, cz = ob["center"]
        sx, sy, sz = ob["size_m"]
        bottom, top = cz - sz / 2, cz + sz / 2
        if cls in NON_BLOCKING or top < 0.05 or bottom > H - 0.02:
            continue
        fp = affinity.rotate(box(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2), ob.get("yaw_rad", 0.0),
                             origin=(cx, cy), use_radians=True)
        obs.append(("object:" + cls, fp))
    walls = {w["id"]: w for w in summary["walls"]}
    for o in summary["openings"]:
        w = walls.get(o["wall_id"])
        if w is None:
            continue
        a, u, _, _ = _frame(w)
        n = _interior_normal(w, floor)
        s = float(np.dot(np.array(o["center"][:2]) - a, u))
        half = o["width_m"] / 2
        if o["type"] == "door":
            obs.append(("door_swing", _rect(a, u, n, s - half, s + half, -0.05, door_clearance_depth(o["width_m"]))))
        elif o["center"][2] - o["height_m"] / 2 < H:  # window sill lower than the item
            obs.append(("low_window", _rect(a, u, n, s - half, s + half, -0.05, 0.10)))
    return obs


def _free_runs(length, blocked):
    free, cur = [], 0.0
    for s0, s1 in sorted(blocked):
        if s0 > cur:
            free.append((cur, min(s0, length)))
        cur = max(cur, s1)
    if cur < length:
        free.append((cur, length))
    return [(a, b) for a, b in free if b > a]


def fit_check(summary, L, W, H, clearance=0.05, extra_obstacles=None):
    """L = length along the wall, W = depth, H = height (metres).
    extra_obstacles: optional [(reason, shapely geometry)], e.g. from occupancy_obstacles() on the point cloud."""
    floor = floor_polygon(summary["walls"])
    obs = obstacles(summary, H, floor) + list(extra_obstacles or [])
    res = []
    for w in summary["walls"]:
        a, u, _, length = _frame(w)
        if length < 0.3:
            continue
        n = _interior_normal(w, floor)
        strip = _rect(a, u, n, 0.0, length, WALL_EPS, W + clearance)
        blocked, reasons = [], []

        def block(geom, why):
            inter = strip.intersection(geom)
            if inter.is_empty or inter.area < 1e-4:
                return
            ss = [float(np.dot(np.array(p) - a, u)) for g in getattr(inter, "geoms", [inter])
                  if g.geom_type == "Polygon" and g.area > 1e-4 for p in g.exterior.coords]
            if not ss:
                return
            blocked.append((min(ss), max(ss)))
            reasons.append(why)

        if floor is not None:  # parts of the strip outside the room (other room shapes, alcoves)
            block(strip.difference(floor.buffer(FLOOR_TOL)), "outside_room")
        for ow in summary["walls"]:
            if ow["id"] != w["id"]:
                oa, ob_ = np.array(ow["a"], float), np.array(ow["b"], float)
                block(LineString([tuple(oa), tuple(ob_)]).buffer(0.02), "wall")
        for why, geom in obs:
            block(geom, why)
        runs = _free_runs(length, blocked)
        best = max(runs, key=lambda r: r[1] - r[0], default=(0.0, 0.0))
        run = best[1] - best[0]
        fits = bool(run >= L + 2 * clearance and w["height_m"] >= H)
        res.append({"wall_id": w["id"], "wall_length_m": round(length, 3), "longest_free_run_m": round(run, 3),
                    "fits": fits, "blocked_by": sorted(set(reasons)),
                    "place_at_m": round((best[0] + best[1]) / 2, 3) if fits else None})
    return {"item_LxWxH_m": [L, W, H], "clearance_m": clearance, "walls": res,
            "any_wall_fits": any(r["fits"] for r in res),
            "max_free_run_m": max((r["longest_free_run_m"] for r in res), default=0.0)}


def occupancy_obstacles(xyz, walls, H, cell=0.05, z_min=0.08, min_pts=5, min_cells=6, wall_margin=0.25):
    """Obstacles straight from the point cloud, no object recognition: every 2-D cell that has >= min_pts points
    between z_min and the item's height H is occupied; cells within wall_margin of a wall line are the wall itself and
    are dropped; connected groups of >= min_cells cells become one obstacle (their convex hull).
    xyz: (N, 3) metres, z up, floor at z = 0, same frame as the walls.
    Defaults were picked on the first 30 SpatialLM-Testset scenes (scripts/eval_fit_occupancy.py reports the other 77)."""
    from scipy import ndimage
    from shapely.geometry import MultiPoint

    pts = xyz[(xyz[:, 2] > z_min) & (xyz[:, 2] < H)][:, :2]
    if len(pts) == 0:
        return []
    lo = pts.min(0) - cell
    ij = np.floor((pts - lo) / cell).astype(int)
    shape = ij.max(0) + 2
    count = np.zeros(shape, int)
    np.add.at(count, (ij[:, 0], ij[:, 1]), 1)
    occ = count >= min_pts
    centres = lo + (np.stack(np.nonzero(occ), 1) + 0.5) * cell
    keep = np.ones(len(centres), bool)
    for w in walls:  # distance of every occupied cell centre to every wall segment
        a, b = np.array(w["a"], float), np.array(w["b"], float)
        d = b - a
        t = np.clip(((centres - a) @ d) / max(d @ d, 1e-9), 0, 1)
        keep &= np.linalg.norm(centres - (a + t[:, None] * d), axis=1) > wall_margin
    occ[:] = False
    kept = np.floor((centres[keep] - lo) / cell).astype(int)
    occ[kept[:, 0], kept[:, 1]] = True
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    out = []
    for k in range(1, n + 1):
        ii = np.argwhere(lab == k)
        if len(ii) < min_cells:
            continue
        corners = np.concatenate([lo + (ii + o) * cell for o in ((0, 0), (0, 1), (1, 0), (1, 1))])
        out.append(("occupied", MultiPoint([tuple(c) for c in corners]).convex_hull))
    return out


def decisive_margin(result, summary, H):
    """Relative margin of the wall that decides a fit_check() result: (longest free run - needed length) / wall length
    for the best wall that is tall enough; positive = room to spare, negative = short by that much.  None if no wall."""
    L, _, _ = result["item_LxWxH_m"]
    need = L + 2 * result["clearance_m"]
    heights = {w["id"]: w["height_m"] for w in summary["walls"]}
    cands = [((x["longest_free_run_m"] - need) / max(x["wall_length_m"], 1e-6), x["longest_free_run_m"] - need)
             for x in result["walls"] if heights.get(x["wall_id"], 0) >= H]
    return max(cands, key=lambda c: c[1])[0] if cands else None


def fit_verdict(summary, xyz, L, W, H, clearance=0.05, band=0.0):
    """Two opinions on the same rule: obstacles = SpatialLM's furniture boxes, and obstacles = whatever occupies the
    floor in the point cloud.  "fits" / "does_not_fit" only when both agree, otherwise "please_check".
    On the 77 held-out SpatialLM-Testset rooms the two agree on 76 % of (room, item) pairs and are right on 90 % of
    those, against 83 % for the boxes alone (scripts/eval_fit_occupancy.py).

    band (e.g. 0.05): also answer "please_check" when the deciding wall's margin is within band x its length, to absorb
    the reconstruction's overall scale error.  Off by default; in simulation (scripts/eval_fit_scale.py) 0.05 turns ~8 %
    of answers into "please_check" and catches about half of the verdicts that scale error alone would flip."""
    by_boxes = fit_check(summary, L, W, H, clearance)
    by_cloud = fit_check(dict(summary, objects=[]), L, W, H, clearance,
                         extra_obstacles=occupancy_obstacles(np.asarray(xyz, float), summary["walls"], H))
    a, b = by_boxes["any_wall_fits"], by_cloud["any_wall_fits"]
    verdict = "fits" if a and b else "does_not_fit" if not (a or b) else "please_check"
    margins = [m for m in (decisive_margin(by_boxes, summary, H), decisive_margin(by_cloud, summary, H)) if m is not None]
    margin = min(margins, key=abs) if margins else None
    close_call = bool(band and verdict != "please_check" and margin is not None and abs(margin) < band)
    return {"verdict": "please_check" if close_call else verdict, "close_call": close_call,
            "margin_rel_to_wall": None if margin is None else round(margin, 4),
            "by_furniture_boxes": by_boxes, "by_point_cloud": by_cloud}
