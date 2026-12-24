"""Pick real apartment plans with complex rooms from Swiss Dwellings (CC BY 4.0) for scripts/sim_render.py.

    envs/plan/bin/python -I scripts/sim_plans.py            # development + first held-out set
    envs/plan/bin/python -I scripts/sim_plans.py --final    # second held-out set: whole homes from buildings not used before
    envs/plan/bin/python -I scripts/sim_plans.py --check    # third held-out set, same rule; not used while the method was still being changed
    envs/plan/bin/python -I scripts/sim_plans.py --fresh    # fourth held-out set, same rule, for the door and window changes of the last iteration

Selection is random (fixed seed) within shape classes, one plan per site, development and test on different sites:
  R* one complex space per plan is photographed (8+ corners; "s" = with walls that are not at right angles)
  H* every space of the home is photographed: H1 studio / 1 bedroom, H2 two bedrooms, H3 3B2B, H4 4B3B (or larger)
Areas that touch without a wall between them (open kitchens, halls) are merged into one space: that is the outline a
floor plan has to show.
Data: Swiss Dwellings v3.0.0, Archilyse AG, https://doi.org/10.5281/zenodo.7788422
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/swiss_dwellings/swiss-dwellings-v3.0.0/geometries.csv"
OUT = ROOT / "data/sim/plans"
INDOOR = {"ROOM", "BEDROOM", "LIVING_ROOM", "LIVING_DINING", "KITCHEN", "KITCHEN_DINING", "DINING", "CORRIDOR", "BATHROOM", "STOREROOM", "STUDIO"}
csv.field_size_limit(10**9)


def clean(p, tol=0.03):
    """Drop needle spikes and points that do not change the outline by more than tol."""
    q = p.buffer(-0.04, join_style="mitre").buffer(0.04, join_style="mitre").simplify(tol)
    return max(getattr(q, "geoms", [q]), key=lambda g: g.area) if not q.is_empty else p


def describe(p):
    c = np.array(p.exterior.coords)[:-1]
    e = np.roll(c, -1, 0) - c
    L = np.linalg.norm(e, axis=1)
    a = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 90
    main = a[L.argmax()]
    off = np.abs((a - main + 45) % 90 - 45)
    return {"corners": len(c), "slanted_m": float(L[off > 6].sum()), "area": p.area,
            "convexity": p.area / p.convex_hull.area, "holes": len(p.interiors)}


def spaces(areas, walls):
    """Merge areas that share an edge without a wall."""
    n = len(areas)
    up = list(range(n))

    def find(i):
        while up[i] != i:
            i = up[i]
        return i

    for i in range(n):
        for j in range(i):
            if areas[i][1].distance(areas[j][1]) < 0.02:
                g = areas[i][1].buffer(0.015).intersection(areas[j][1].buffer(0.015)).difference(walls.buffer(0.02))
                if g.area / 0.03 > 0.6:  # more than 0.6 m of open edge
                    up[find(i)] = find(j)
    grp = defaultdict(list)
    for i in range(n):
        grp[find(i)].append(i)
    out = []
    for g in grp.values():
        u = unary_union([areas[i][1].buffer(0.012, join_style="mitre") for i in g]).buffer(-0.012, join_style="mitre")
        u = clean(max(getattr(u, "geoms", [u]), key=lambda q: q.area))
        out.append({"type": "+".join(sorted({areas[i][0] for i in g})), "poly": u})
    return out


def main():
    rows, done = defaultdict(list), []
    f = csv.DictReader(open(SRC))
    keep = {"area", "separator", "opening"}
    for d in f:
        if d["apartment_id"] and d["unit_usage"] == "RESIDENTIAL" and d["entity_type"] in keep:
            rows[(d["apartment_id"], d["site_id"], d["floor_id"])].append((d["entity_type"], d["entity_subtype"], d["geometry"], float(d["elevation"]), float(d["height"])))
    floors = defaultdict(set)
    for a, s, fl in rows:
        floors[(a, s)].add(fl)
    keys = sorted(k for k in rows if len(floors[k[:2]]) == 1)
    final = "fresh" if "--fresh" in sys.argv else "check" if "--check" in sys.argv else "final" if "--final" in sys.argv else ""
    rng = random.Random({"fresh": 2028, "check": 2027, "final": 2026, "": 7}[final])
    rng.shuffle(keys)
    print("single-floor apartments", len(keys))
    want = {"Rd": 4, "Rsd": 4, "H1d": 1, "H2d": 1, "H3d": 2, "H4d": 1, "Rt": 6, "Rst": 6, "H1t": 2, "H2t": 2, "H3t": 4, "H4t": 3}
    site_split, used_sites, stat, seen = {}, set(), [], 0
    if final:
        want = {k: 0 for k in want} | ({"H1t": 1, "H2t": 2, "H3t": 3, "H4t": 3} if final == "final" else {"H2t": 2, "H3t": 3, "H4t": 3} if final == "check" else {"H2t": 1, "H3t": 2, "H4t": 2})
        used_sites = {json.loads(f.read_text())["source"]["site_id"] for f in OUT.glob("*.json") if not any(f"_{x}_" in f.name for x in {"final": ("final", "check", "fresh"), "check": ("check", "fresh"), "fresh": ("fresh",)}[final])}
    got = {k: [] for k in want}
    for k in keys:
        if all(len(got[q]) >= n for q, n in want.items()) and seen > 1500 or seen > 20000:
            break
        seen += 1
        g = rows[k]
        z = min(e for t, s, _, e, _ in g if t == "area") if any(t == "area" for t, *_ in g) else 0
        areas = [(s, wkt.loads(w).buffer(0)) for t, s, w, e, h in g if t == "area" and s in INDOOR]
        areas = [(s, max(getattr(p, "geoms", [p]), key=lambda q: q.area)) for s, p in areas if p.area > 0.6]
        if areas and not any("LIVING" in s or s in ("DINING", "KITCHEN_DINING") for s, _ in areas):  # "ROOM" = bedroom or living room
            big = max((i for i in range(len(areas)) if areas[i][0] in ("ROOM", "BEDROOM")), key=lambda i: areas[i][1].area, default=None)
            if big is not None:
                areas[big] = ("LIVING_ROOM", areas[big][1])
        beds, baths = sum(s in ("ROOM", "BEDROOM") for s, _ in areas), sum(s == "BATHROOM" for s, _ in areas)
        walls = [wkt.loads(w).buffer(0) for t, s, w, e, h in g if t == "separator" and s != "RAILING"]
        ops = [(s, wkt.loads(w).buffer(0), e - z, h) for t, s, w, e, h in g if t == "opening"]
        if len(areas) < 3 or not walls:
            continue
        W = unary_union(walls + [o[1] for o in ops])
        sp = spaces(areas, W)
        for s in sp:
            s.update(describe(s["poly"]))
        stat += [(s["corners"], s["slanted_m"] > 0.8) for s in sp if s["area"] > 8]
        # every outline must be closed by walls / openings, otherwise the data itself has a gap
        def closed(s):
            return s["poly"].exterior.difference(W.buffer(0.06)).length < 0.15 and not s["poly"].interiors
        site = k[1]
        if site in used_sites or not all(o[1].minimum_rotated_rectangle.area > 0 for o in ops):
            continue
        split = site_split.setdefault(site, "d" if rng.random() < 0.45 and not final else "t")
        pick = None
        big = [i for i, s in enumerate(sp) if s["corners"] >= 8 and 14 <= s["area"] <= 60 and s["convexity"] < 0.93 and closed(s)]
        total = sum(s["area"] for s in sp)
        if big:
            i = max(big, key=lambda i: sp[i]["corners"])
            c = ("Rs" if sp[i]["slanted_m"] > 0.8 else "R") + split
            if len(got[c]) < want[c]:
                pick, shoot = c, [i]
        home = "H4" if beds >= 4 and baths >= 3 else "H3" if beds == 3 and baths == 2 else "H2" if beds == 2 and baths >= 1 else "H1" if beds <= 1 and baths == 1 else None
        if home and len(got[home + split]) < want[home + split] and sum(s["poly"].area for s in sp) < 260 and all(closed(s) for s in sp) and max(s["corners"] for s in sp) >= 6:
            pick, shoot = home + split, list(range(len(sp)))  # whole homes are rarer than rooms, so they come first
        if pick is None:
            continue
        used_sites.add(site)
        c0 = np.array(unary_union([s["poly"] for s in sp]).centroid.coords[0])
        co = lambda p: (np.array(p.exterior.coords)[:-1] - c0).round(4).tolist()
        pid = f"{pick[:-1]}_{'dev' if split == 'd' else final or 'test'}_{len(got[pick]):02d}"
        wu = unary_union(walls)
        wl = list(getattr(wu, "geoms", [wu]))
        plan = {"id": pid, "source": {"dataset": "Swiss Dwellings v3.0.0 (CC BY 4.0)", "apartment_id": k[0], "site_id": k[1], "floor_id": k[2]},
                "height": 2.6, "shoot": shoot, "bedrooms": beds, "bathrooms": baths,
                "rooms": [{"type": s["type"], "polygon": co(s["poly"]), "corners": s["corners"], "slanted_m": round(s["slanted_m"], 2),
                           "area": round(s["area"], 2)} for s in sp],
                "walls": [{"outer": co(w), "holes": [(np.array(r.coords)[:-1] - c0).round(4).tolist() for r in w.interiors]} for w in wl if w.geom_type == "Polygon"],
                "doors": [{"type": s, "polygon": co(p), "top": round(min(max(e + h, 1.95), 2.2), 2)} for s, p, e, h in ops if s != "WINDOW"],
                "windows": [{"polygon": co(p), "sill": round(max(e, 0.0), 2), "top": round(e + h, 2)} for s, p, e, h in ops if s == "WINDOW"]}
        got[pick].append(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    for ps in got.values():
        for p in ps:
            (OUT / f"{p['id']}.json").write_text(json.dumps(p))
            r = [p["rooms"][i] for i in p["shoot"]]
            print(p["id"], f"{p['bedrooms']}B{p['bathrooms']}B", "spaces", len(r), "corners", [x["corners"] for x in r], "slanted m", [x["slanted_m"] for x in r], "m2", [round(x["area"]) for x in r])
    s = np.array(stat, float)
    print(f"spaces over 8 m2 in {seen} random homes: n={len(s)} median corners {np.median(s[:, 0]):.0f}, 8+ corners {np.mean(s[:, 0] >= 8):.0%}, slanted walls {np.mean(s[:, 1]):.0%}")


if __name__ == "__main__":
    main()
