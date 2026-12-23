"""Rooms -> one plan of the whole home.

Every room is photographed on its own (the app has a "next room" button) inside one running AR session, so all room
outlines already live in one coordinate system up to the drift of the phone's tracking. This module

  1. turns each room by its small heading drift and snaps walls to the directions the home really uses (slanted walls stay)
  2. shifts rooms against tracking drift so that a door seen from both sides is one door and rooms do not overlap; space that
     two rooms claim goes to the room whose photos were taken there
  3. gives floor space under wardrobes back to the room (a bump whose whole front was seen as wide doors)
  4. joins doors and windows of both sides, says which rooms a door connects, builds wall bodies between the rooms

Works for any number of rooms and any outline with straight walls. CPU, a few milliseconds.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon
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


def join_leftover_doors(rooms, doors, reach=0.6, turn=35.0, min_outside=0.55, max_unseen=1.2, min_window=0.7):
    """Doors the wall pairing left with nobody on the other side. Two of them close together are one door seen from two rooms
    whose walls came out slightly turned or shifted; one that opens into a photographed room leads there. What is left leads
    outside, where an opening narrower than min_outside is not a door. Openings with little evidence get "confirm": true."""
    P = [Polygon(p).buffer(0) for p in rooms]
    left = [i for i, d in enumerate(doors) if d["kind"] != "window" and d["rooms"][1] is None]
    mid = {i: (np.array(doors[i]["p0"]) + doors[i]["p1"]) / 2 for i in left}
    way = {i: (np.array(doors[i]["p1"]) - doors[i]["p0"]) / max(doors[i]["width"], 1e-6) for i in left}
    gone = set()
    for _, i, j in sorted((np.linalg.norm(mid[i] - mid[j]), i, j) for i in left for j in left if i < j and doors[i]["rooms"][0] != doors[j]["rooms"][0]):
        if i in gone or j in gone or np.linalg.norm(mid[i] - mid[j]) > reach or abs(way[i] @ way[j]) < np.cos(np.radians(turn)):
            continue
        a, b = (i, j) if doors[i]["votes"] >= doors[j]["votes"] else (j, i)
        gone.add(b)
        d = doors[a]
        n = np.array([way[a][1], -way[a][0]])
        d.update(rooms=[d["rooms"][0], doors[b]["rooms"][0]], votes=d["votes"] + doors[b]["votes"], sides=2, thickness=float(np.clip((mid[b] - mid[a]) @ n, 0.05, 0.3)))
    for i in left:
        d = doors[i]
        if i in gone or d["rooms"][1] is not None:
            continue
        n = np.array([way[i][1], -way[i][0]])
        q0, q1 = np.array(d["p0"]) + 0.1 * way[i], np.array(d["p1"]) - 0.1 * way[i]
        hit = [(P[k].intersection(Polygon([q0, q1, q1 + n * MAX_WALL, q0 + n * MAX_WALL])).area, k) for k in range(len(P)) if k != d["rooms"][0]]
        area, k = max(hit, default=(0, 0))
        if area > 0.1 * d["width"]:
            d.update(rooms=[d["rooms"][0], k], thickness=float(np.clip(LineString([q0, q1]).distance(P[k]), 0.05, MAX_WALL)))
        elif d["width"] < min_outside:
            gone.add(i)
    out = [d for i, d in enumerate(doors) if i not in gone and (d["kind"] != "window" or d["width"] >= min_window)]
    for d in out:  # right less than half the time, so ask the user: seen in two photos only, or wide while the next room does not show it
        d["confirm"] = d["sides"] == 1 and (d["votes"] < 3 or d["kind"] != "window" and d["rooms"][1] is not None and d["width"] > max_unseen)
        q0, q1 = np.array(d["p0"]), np.array(d["p1"])
        t = (q1 - q0) / max(np.linalg.norm(q1 - q0), 1e-6)
        n = np.array([t[1], -t[0]]) * d["thickness"]
        d["polygon"] = [q0.tolist(), q1.tolist(), (q1 + n).tolist(), (q0 + n).tolist()]
    return out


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


def move_openings(old, new, ops):
    """Openings of a changed outline: each stays on the wall it lies on, if that wall still exists."""
    E, F, keep = _edges(old), _edges(new), []
    for o in ops:
        A, t = E[0][o["wall"]], E[3][o["wall"]]
        p0, p1 = A + t * o["start"], A + t * o["end"]
        for j in range(len(new)):
            if F[3][j] @ t > 0.99 and abs((p0 - F[0][j]) @ F[4][j]) < 0.12:
                u, v = max((p0 - F[0][j]) @ F[3][j], 0), min((p1 - F[0][j]) @ F[3][j], F[2][j])
                if v - u > 0.6 * (o["end"] - o["start"]):
                    keep.append({**o, "wall": j, "start": float(u), "end": float(v)})
                    break
    return keep


def fill_wardrobes(rooms, openings, min_width=1.2, depth=(0.30, 0.85), cover=0.7):
    """A bump into the room, as deep as a wardrobe, whose whole front looks like wide doors, with no photographed room behind
    it, is a wardrobe: the floor it stands on belongs to the room."""
    rooms, openings = list(rooms), list(openings)
    for k in range(len(rooms)):
        for _ in range(4):
            p, ops = rooms[k], openings[k]
            _, _, L, t, n = _edges(p)
            N, done = len(p), True
            turn = [t[i - 1][0] * t[i][1] - t[i - 1][1] * t[i][0] for i in range(N)]  # at the start of wall i; negative: bump
            for i in range(N):
                w = sum(o["end"] - o["start"] for o in ops if o["wall"] == i and o["kind"] != "window")
                if w < min_width or w < cover * L[i]:
                    continue
                d = [x for x, bump in ((L[i - 1], turn[i] < -0.8), (L[(i + 1) % N], turn[(i + 1) % N] < -0.8)) if bump]
                if not d or not depth[0] <= min(d) <= depth[1]:
                    continue
                a, b, h = p[i], p[(i + 1) % N], n[i] * min(d)
                box = Polygon([a - n[i] * 0.02, b - n[i] * 0.02, b + h, a + h])
                if any(Polygon(q).buffer(0).intersection(box).area > 0.25 * box.area for j, q in enumerate(rooms) if j != k):
                    continue
                q = Polygon(p).buffer(0).union(box).buffer(0.06, join_style="mitre").buffer(-0.06, join_style="mitre").simplify(0.03)
                if q.geom_type != "Polygon" or q.interiors:
                    continue
                new = ccw(np.array(q.exterior.coords)[:-1])
                rooms[k], openings[k], done = new, move_openings(p, new, [o for o in ops if o["wall"] != i]), False
                break
            if done:
                break
    return rooms, openings


def split_shared(P, C, min_depth=0.35, margin=0.05, max_wrong=0.15):
    """Two rooms joined by a wide opening: the photos of each look into the other, and both outlines take the same space.
    They are split along the wall line (of either outline) that best separates where the photos of the two rooms were taken.
    P: shapely outlines, C: camera points per room. -> set of changed rooms, pairs that were split (they are connected)."""
    changed, joined = set(), []
    clean = lambda q: q.buffer(-0.15, join_style="mitre").buffer(0.15, join_style="mitre")  # noqa: E731
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if P[a].geom_type != "Polygon" or P[b].geom_type != "Polygon":
                continue
            I = P[a].intersection(P[b])
            if I.area < 0.3 or I.buffer(-min_depth / 2).is_empty:
                continue
            I = max(getattr(I, "geoms", [I]), key=lambda g: g.area)
            ca, cb = (np.array([c.coords[0] for c in q]) for q in (C[a], C[b]))
            if len(ca) < 3 or len(cb) < 3 or not (any(I.contains(c) for c in C[a]) and any(I.contains(c) for c in C[b])):
                continue  # one-sided spill: give_back
            best = None
            for own, p in ((a, P[a]), (b, P[b])):
                A, _, L, t, n = _edges(ccw(np.array(p.exterior.coords)[:-1]))
                for i in np.flatnonzero(L > 0.3):
                    o = n[i] @ A[i]
                    far = max(n[i] @ ca.mean(0) - o, n[i] @ cb.mean(0) - o, key=abs)
                    side = 1 if (n[i] @ ca.mean(0)) < (n[i] @ cb.mean(0)) else -1
                    wrong = np.sum(side * (ca @ n[i] - o) > 0.1) + np.sum(side * (cb @ n[i] - o) < -0.1)
                    r = np.array(I.exterior.coords) @ n[i] - o
                    if wrong > max_wrong * (len(ca) + len(cb)) or abs(far) < 0.2 or r.max() < -0.3 or r.min() > 0.3:
                        continue
                    wall = 0.0  # wall seen along this line, in both outlines
                    for q in (P[a], P[b]):
                        A2, _, L2, t2, n2 = _edges(ccw(np.array(q.exterior.coords)[:-1]))
                        m = (np.abs(t2 @ n[i]) < 0.05) & (np.abs(A2 @ n[i] - o) < 0.2)
                        wall += L2[m].sum()
                    k = (-wrong, wall)
                    if best is None or k > best[0]:
                        best = (k, n[i] * side, o * side)
            if best is None:
                continue
            _, n, o = best  # a lies on the side n x < o
            T = np.array([-n[1], n[0]])
            half = lambda s, e: Polygon([n * o + T * 99 + n * e, n * o - T * 99 + n * e, n * o - T * 99 + n * s * 99, n * o + T * 99 + n * s * 99])  # noqa: E731, B023
            new = [clean(P[a].difference(I.buffer(margin).union(P[b]).intersection(half(1, -margin)))), clean(P[b].difference(I.buffer(margin).union(P[a]).intersection(half(-1, margin))))]
            new = [max(getattr(q, "geoms", [q]), key=lambda g: g.area).simplify(0.03) for q in new]
            if all(q.geom_type == "Polygon" and q.area > 0.8 and not q.interiors for q in new):
                P[a], P[b] = new
                changed |= {a, b}
                joined.append((a, b))
    return changed, joined


def give_back(rooms, min_depth=0.35):
    """An outline that runs through an open door into the next room: the space belongs to the room whose photos were taken
    there. Needs "cameras" [[x, y], ...] per room; overlaps thinner than min_depth are tracking drift and are left alone."""
    P = [Polygon(ccw(r["polygon"])).buffer(0) for r in rooms]
    C = [[Point(c) for c in r.get("cameras", [])] for r in rooms]
    cut, joined = split_shared(P, C, min_depth)
    for a in range(len(rooms)):
        for b in range(len(rooms)):
            if a == b or P[a].geom_type != "Polygon" or P[b].geom_type != "Polygon":
                continue
            I = P[a].intersection(P[b])
            if I.area < 0.3 or I.buffer(-min_depth / 2).is_empty:
                continue
            na, nb = (sum(I.contains(c) for c in q) for q in (C[a], C[b]))
            if not nb or na:
                continue
            q = P[a].difference(P[b].buffer(0.10, join_style="mitre")).buffer(-0.15, join_style="mitre").buffer(0.15, join_style="mitre")
            q = max(getattr(q, "geoms", [q]), key=lambda g: (sum(g.contains(c) for c in C[a]), g.area))
            q = q.simplify(0.03)
            if q.area > 0.8 and not q.interiors and sum(q.contains(c) for c in C[a]) >= 0.6 * len(C[a]):
                P[a] = q
                cut.add(a)
    out = []
    for k, r in enumerate(rooms):
        if k not in cut:
            out.append(r)
            continue
        new = ccw(np.array(P[k].exterior.coords)[:-1])
        keep = move_openings(ccw(r["polygon"]), new, oriented(r["polygon"], r.get("openings", []))[1])
        parts = [q for q in r.get("partitions", []) if P[k].buffer(0.05).contains(LineString(np.reshape(q, (2, 2))))]
        for a, b in joined:  # the wide opening: the part of the new wall that neither outline had before
            if a != k:
                continue
            seen = unary_union([Polygon(rooms[i]["polygon"]).exterior for i in (a, b)]).buffer(0.2)
            A, B, L, t, _ = _edges(new)
            free = [(g.length, i, g) for i in range(len(new)) for h in [LineString([A[i], B[i]]).intersection(P[b].buffer(0.3)).difference(seen)] for g in getattr(h, "geoms", [h]) if g.length > 0.8]
            if free:
                _, i, g = max(free, key=lambda x: x[0])
                u, v = sorted((np.array(c) - A[i]) @ t[i] for c in (g.coords[0], g.coords[-1]))
                if not any(o["wall"] == i and min(o["end"], v) - max(o["start"], u) > 0.3 for o in keep):
                    keep.append(dict(wall=int(i), start=float(u), end=float(v), kind="passage", votes=2))
        out.append({**r, "polygon": new.tolist(), "openings": keep, "partitions": parts})
    return out


def home_plan(rooms, align=True):
    """rooms: [{"polygon", "openings": [{wall, start, end, kind, votes, ...}], "name", "ceiling_height_m", "cameras"}] in one frame,
    in the order they were photographed."""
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
        P, ops = fill_wardrobes(P, ops)
        X = align_rooms(P, ops)
        G = give_back([dict(polygon=p + x, openings=o, cameras=np.reshape(r.get("cameras", []), (-1, 2)) + x) for p, x, o, r in zip(P, X, ops, rooms)])
        P, ops = trim_overlaps([np.asarray(g["polygon"], float) for g in G]), [g["openings"] for g in G]
    else:
        X = np.zeros((len(P), 2))
    joined = join_leftover_doors(P, join_openings(P, ops))
    walls, unseen = wall_bodies(P)
    area = [Polygon(p).area for p in P]
    Q = [q + x for q, x in zip(Q, X)]
    Q = [np.array([s for s in q.reshape(-1, 2, 2) if Polygon(p).buffer(0.1).contains(LineString(s))]).reshape(-1, 2) for q, p in zip(Q, P)]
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
