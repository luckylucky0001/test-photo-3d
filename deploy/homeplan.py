"""Rooms -> one plan of the whole home.

Every room is photographed on its own (the app has a "next room" button) inside one running AR session, so all room
outlines already live in one coordinate system up to the drift of the phone's tracking. This module

  1. turns each room by its small heading drift and snaps walls to the directions the home really uses (slanted walls stay)
  2. shifts rooms by a few centimetres so that a door seen from both sides is one door and rooms do not overlap
  3. joins doors and windows of both sides, says which rooms a door connects, builds wall bodies between the rooms

Works for any number of rooms and any outline with straight walls. CPU, a few milliseconds.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

EXTERIOR = 0.30  # drawn thickness of outside walls; photos taken inside cannot measure it (m)
MAX_WALL = 0.65  # rooms closer than this share a wall (m)


def _edges(poly):
    A = np.asarray(poly, float)
    B = np.roll(A, -1, 0)
    L = np.linalg.norm(B - A, axis=1)
    t = (B - A) / np.maximum(L, 1e-9)[:, None]
    return A, B, L, t, np.c_[t[:, 1], -t[:, 0]]  # outward normal of a counter-clockwise outline


def ccw(poly):
    p = np.asarray(poly, float)
    x, y = p.T
    return p if (x @ np.roll(y, -1) - y @ np.roll(x, -1)) > 0 else p[::-1]


def home_directions(rooms, tol=3.0):
    """Wall directions (degrees, modulo 90) shared by the home, strongest first."""
    a, w = [], []
    for p in rooms:
        _, _, L, t, _ = _edges(p)
        a.append(np.degrees(np.arctan2(t[:, 1], t[:, 0])) % 90), w.append(L)
    a, w = np.concatenate(a), np.concatenate(w)
    out, left = [], np.ones(len(a), bool)
    while left.any() and len(out) < 6:
        d = np.abs((a[:, None] - a[None] + 45) % 90 - 45)
        s = ((d < tol) * w[None] * left[None]).sum(1) * left
        i = int(np.argmax(s))
        if out and s[i] < 1.0:
            break
        m = left & (d[i] < tol)
        r = (a[m] - a[i] + 45) % 90 - 45
        o = np.argsort(r)
        c = np.cumsum(w[m][o])
        out.append((float((a[i] + r[o][np.searchsorted(c, c[-1] / 2)]) % 90), float(s[i])))
        left &= ~m
    return out


def oriented(poly, openings):
    """Counter-clockwise outline, openings renumbered to match."""
    p = np.asarray(poly, float)
    q = ccw(p)
    if q is p:
        return p, openings
    n, L = len(p), np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
    return q, [{**o, "wall": (n - 2 - o["wall"]) % n, "start": float(L[o["wall"]] - o["end"]), "end": float(L[o["wall"]] - o["start"])} for o in openings]


def rotate(p, deg, c):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(p) - c) @ R.T + c


def snap(poly, dirs, tol=3.0):
    """Turn every wall about its middle to the nearest home direction and intersect neighbours again."""
    A, B, L, t, _ = _edges(poly)
    ang = np.degrees(np.arctan2(t[:, 1], t[:, 0]))
    lines = []
    for i in range(len(A)):
        best = min(dirs, key=lambda d: abs((ang[i] - d[0] + 45) % 90 - 45))
        r = (ang[i] - best[0] + 45) % 90 - 45
        a = np.radians(ang[i] - r if abs(r) < tol else ang[i])
        n = np.array([np.sin(a), -np.cos(a)])
        lines.append((n, n @ (A[i] + B[i]) / 2))
    P = []
    for i in range(len(A)):
        (n0, o0), (n1, o1) = lines[i - 1], lines[i]
        M = np.stack([n0, n1])
        if abs(np.linalg.det(M)) < 0.17:
            return np.asarray(poly, float)
        q = np.linalg.solve(M, [o0, o1])
        if np.linalg.norm(q - A[i]) > 0.35:
            return np.asarray(poly, float)
        P.append(q)
    P = np.array(P)
    return P if Polygon(P).is_valid and abs(Polygon(P).area / Polygon(poly).area - 1) < 0.08 else np.asarray(poly, float)


def wall_pairs(rooms, max_gap=MAX_WALL, min_overlap=0.35, over=0.35):
    """Walls of two rooms that face each other across one wall body."""
    E = [_edges(p) for p in rooms]
    out = []
    for a in range(len(rooms)):
        for b in range(a + 1, len(rooms)):
            for i in range(len(E[a][0])):
                Ai, Bi, Li, ti, ni = (x[i] for x in E[a])
                for j in range(len(E[b][0])):
                    Aj, Bj, Lj, tj, nj = (x[j] for x in E[b])
                    if ni @ nj > -0.996:
                        continue
                    s = sorted(((Aj - Ai) @ ti, (Bj - Ai) @ ti))
                    ov = min(s[1], Li) - max(s[0], 0)
                    gap = float(((Aj + Bj) / 2 - Ai) @ ni)
                    if ov > min_overlap and -over < gap < max_gap:
                        out.append(dict(a=a, i=i, b=b, j=j, gap=gap, overlap=float(ov), n=ni, t=ti))
    return out


def _mid(o, E):
    A, _, _, t, _ = E
    return A[o["wall"]] + t[o["wall"]] * (o["start"] + o["end"]) / 2


def align_rooms(rooms, openings, sig_abs=0.6, sig_step=0.05, sig_door=0.03, sig_gap=0.05, sig_wall=0.10, wall=0.14, min_wall=0.08, reach=0.45, rounds=12):
    """Small shifts per room. Tracking drift builds up along the way, so rooms photographed one after the other (list order)
    keep their relative position best. Against that: a door seen from both sides is one door, rooms do not overlap, and
    facing walls are about one wall thickness apart (weak)."""
    n = len(rooms)
    X = np.zeros((n, 2))
    for it in range(rounds):
        P = [p + x for p, x in zip(rooms, X)]
        E = [_edges(p) for p in P]
        rows, rhs = [], []

        def add(a, b, v, r, s):  # (x_b - x_a) . v = r
            c = np.zeros(2 * n)
            if b is not None:
                c[2 * b:2 * b + 2] = v
            if a is not None:
                c[2 * a:2 * a + 2] = -np.asarray(v)
            rows.append(c / s), rhs.append(r / s)

        for r in range(n):
            for v in np.eye(2):
                add(None, r, v, -X[r] @ v, sig_abs)
                if r:
                    add(r - 1, r, v, -(X[r] - X[r - 1]) @ v, sig_step)
        for q in wall_pairs(P):
            a, b = q["a"], q["b"]
            if q["gap"] < min_wall:
                add(a, b, q["n"], min_wall + 0.02 - q["gap"], sig_gap)
            elif q["overlap"] > 0.6:
                e = wall - q["gap"]
                add(a, b, q["n"], e, sig_wall * (1 + (e / 0.12) ** 2))
            best = None
            for o in openings[a]:
                for u in openings[b]:
                    if o["wall"] == q["i"] and u["wall"] == q["j"] and "window" not in (o["kind"], u["kind"]):
                        d = (_mid(u, E[b]) - _mid(o, E[a])) @ q["t"]
                        if abs(d) < reach and (best is None or abs(d) < abs(best)):
                            best = d
            if best is not None:
                add(a, b, q["t"], -best, sig_door * (1 + (best / 0.25) ** 2))
        dx = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0].reshape(n, 2)
        X += dx
        if np.abs(dx).max() < 1e-3:
            break
    return X


def trim_overlaps(rooms, min_wall=0.08):
    """Whatever overlap is left: both rooms give way to the middle of the overlap, wall by wall."""
    rooms = [p.copy() for p in rooms]
    for _ in range(3):
        moved = False
        for q in wall_pairs(rooms, max_gap=min_wall):
            if q["gap"] >= min_wall - 1e-3:
                continue
            d = (min_wall - q["gap"]) / 2 + 5e-4
            for r, k, s in ((q["a"], q["i"], -1), (q["b"], q["j"], 1)):
                new = rooms[r].copy()
                m = len(new)
                E = _edges(new)
                n = q["n"] * s * d
                for v, nb in ((k, k - 1), ((k + 1) % m, (k + 1) % m)):  # slide along the neighbouring walls
                    t = E[3][nb]
                    den = t @ q["n"]
                    new[v] = new[v] + (t * (n @ q["n"]) / den if abs(den) > 0.3 else n)
                if Polygon(new).is_valid and Polygon(new).area > 0.7 * Polygon(rooms[r]).area:
                    rooms[r] = new
                    moved = True
        if not moved:
            break
    return rooms


def join_openings(rooms, openings, drop_below=2):
    """Doors and windows of the home. Doors know the rooms on both sides (None = outside or a space nobody photographed)."""
    E = [_edges(p) for p in rooms]
    pairs = wall_pairs(rooms, min_overlap=0.2)
    used, out = set(), []
    for a, ops in enumerate(openings):
        for x, o in enumerate(ops):
            if (a, x) in used:
                continue
            A, _, _, t, n = (e[o["wall"]] for e in E[a])
            p0, p1 = A + t * o["start"], A + t * o["end"]
            seen = [(o["end"] - o["start"], o["votes"], p0, p1)]
            other, thick = None, None
            for q in pairs:
                if (q["a"], q["i"]) == (a, o["wall"]):
                    b, j = q["b"], q["j"]
                elif (q["b"], q["j"]) == (a, o["wall"]):
                    b, j = q["a"], q["i"]
                else:
                    continue
                Ab, _, Lb, tb, _ = (e[j] for e in E[b])
                s = sorted(((p0 - Ab) @ tb, (p1 - Ab) @ tb))
                cover = (min(s[1], Lb) - max(s[0], 0)) / max(s[1] - s[0], 1e-6)
                if cover < 0.5:
                    continue
                if other is None or cover > other[1]:
                    other, thick = (b, cover), max(q["gap"], 0.05)
                for y, u in enumerate(openings[b]):
                    if u["wall"] == j and (b, y) not in used and (u["kind"] == "window") == (o["kind"] == "window"):
                        if min(u["end"], s[1]) - max(u["start"], s[0]) > 0.5 * min(u["end"] - u["start"], s[1] - s[0]):
                            used.add((b, y))
                            seen.append((u["end"] - u["start"], u["votes"], Ab + tb * u["end"], Ab + tb * u["start"]))
                            other, thick = (b, 2.0), max(q["gap"], 0.05)
            if o["kind"] == "window" and other is not None:
                continue  # glass towards a photographed room: mirror, picture or glazed door seen as a window
            w = np.array([s[1] for s in seen], float)
            c0 = sum(k * ((s[2] - A) @ t) for k, s in zip(w, seen)) / w.sum()
            c1 = sum(k * ((s[3] - A) @ t) for k, s in zip(w, seen)) / w.sum()
            th = thick if thick is not None else EXTERIOR
            q0, q1 = A + t * c0, A + t * c1
            out.append(dict(kind=o["kind"], rooms=[a, other[0] if other else None], p0=q0.tolist(), p1=q1.tolist(), width=float(c1 - c0), thickness=float(th),
                            polygon=[q0.tolist(), q1.tolist(), (q1 + n * th).tolist(), (q0 + n * th).tolist()], votes=int(w.sum()), sides=len(seen),
                            top=o.get("top"), bottom=o.get("bottom")))
    return out


def wall_bodies(rooms, exterior=EXTERIOR):
    """-> wall polygons, spaces enclosed by the home that nobody photographed (shafts, closets)."""
    R = unary_union([Polygon(p).buffer(0) for p in rooms])
    h = MAX_WALL / 2
    shell = R.buffer(h, join_style=2).buffer(-h, join_style=2)
    parts = list(getattr(shell, "geoms", [shell]))
    full = unary_union([Polygon(p.exterior) for p in parts])
    unseen = [g for g in getattr(full.difference(shell), "geoms", [full.difference(shell)]) if g.area > 0.15]
    W = set_precision(full.buffer(exterior, join_style=2).difference(R).difference(unary_union(unseen)) if unseen else full.buffer(exterior, join_style=2).difference(R), 1e-3)
    return [w for w in getattr(W, "geoms", [W]) if w.area > 0.01], unseen


def home_plan(rooms, align=True):
    """rooms: [{"polygon", "openings": [{wall, start, end, kind, votes, ...}], "name", "ceiling_height_m"}] in one frame."""
    t0 = time.time()
    P, ops = zip(*(oriented(r["polygon"], r.get("openings", [])) for r in rooms))
    P = list(P)
    Q = [np.array(r.get("partitions", []), float).reshape(-1, 2) for r in rooms]  # walls that end inside a room move with it
    turn = np.zeros(len(P))
    if align:
        for _ in range(2):
            dirs = home_directions(P)
            for k, p in enumerate(P):
                _, _, L, t, _ = _edges(p)
                a = np.degrees(np.arctan2(t[:, 1], t[:, 0]))
                r = (a - dirs[0][0] + 45) % 90 - 45
                m = np.abs(r) < 3
                if L[m].sum() > 0.5 * L.sum():
                    o = np.argsort(r[m])
                    c = np.cumsum(L[m][o])
                    d = -float(r[m][o][np.searchsorted(c, c[-1] / 2)])
                    P[k], turn[k] = rotate(p, d, p.mean(0)), turn[k] + d
                    Q[k] = rotate(Q[k], d, p.mean(0)) if len(Q[k]) else Q[k]
        dirs = home_directions(P)
        P = [snap(p, dirs) for p in P]
        X = align_rooms(P, ops)
        P = trim_overlaps([p + x for p, x in zip(P, X)])
    else:
        X = np.zeros((len(P), 2))
    joined = join_openings(P, ops)
    walls, unseen = wall_bodies(P)
    area = [Polygon(p).area for p in P]
    Q = [q + x for q, x in zip(Q, X)]
    return dict(rooms=[dict(name=r.get("name", f"room {k + 1}"), polygon=p.tolist(), partitions=Q[k].reshape(-1, 2, 2).tolist(), area_m2=a, ceiling_height_m=r.get("ceiling_height_m"),
                            shift_cm=[float(100 * v) for v in x], turn_deg=float(d)) for k, (r, p, a, x, d) in enumerate(zip(rooms, P, area, X, turn))],
                openings=joined, walls=[dict(outer=np.array(w.exterior.coords).tolist(), holes=[np.array(h.coords).tolist() for h in w.interiors]) for w in walls],
                unseen=[np.array(u.exterior.coords).tolist() for u in unseen if u.geom_type == "Polygon"], net_area_m2=float(sum(area)),
                connections=sorted({tuple(sorted(o["rooms"])) for o in joined if o["kind"] != "window" and o["rooms"][1] is not None}), seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rooms", nargs="+", type=Path, help="room JSON files (polygon + openings) in one AR frame")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    H = home_plan([json.loads(f.read_text()) for f in a.rooms])
    a.out.write_text(json.dumps(H, indent=1, default=float))
    print(f"{len(H['rooms'])} rooms, {H['net_area_m2']:.1f} m2 net, {len(H['openings'])} openings, {H['seconds'] * 1000:.0f} ms -> {a.out}")


if __name__ == "__main__":
    main()
