"""Point cloud -> vector floor plan (room outline) with plain geometry: no learned weights, CPU only.

    envs/plan/bin/python deploy/floorplan.py --points room/layout/points_aligned.ply --out room/plan

Every dependency is permissively licensed (numpy, scipy, shapely, opencv: BSD / Apache-2.0), so unlike SpatialLM
this step may be used commercially.

Input: a cloud with z up, metres, floor near z = 0 (deploy/align.py or deploy/layout.py do that). Walls need not be
axis-aligned or meet at 90 degrees.

Steps
  1. floor / ceiling height from the height histogram; 2-D rasters of the cloud (2.5 cm cells)
       wall evidence   how much of the height between floor and ceiling is occupied above a cell
       room evidence   the cell holds any structure, or was seen through (camera rays, when cameras are given)
  2. wall directions (dominant right-angle frame + extra directions with enough support) and wall lines
     (greedy: longest supported line first, remove its points, repeat)
  3. the lines cut the plane into cells; a minimum cut labels every cell inside / outside: it pays for empty area
     inside, for evidence left outside, and for boundary that no wall evidence supports
  4. the inside cells become one polygon; short unsupported jogs are removed and every wall is re-fitted
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra, maximum_flow
from scipy.spatial import cKDTree
from shapely import STRtree, contains_xy
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import polygonize, unary_union


@dataclass
class Params:
    cell: float = 0.025          # raster cell (m)
    voxel: float = 0.02          # working resolution of the cloud (m)
    normal_k: int = 16
    line_tol: float = 0.06       # points within this distance belong to a line (m)
    min_support: float = 0.20    # shortest supported wall length that creates a line (m)
    max_lines: int = 70
    beta: float = 0.55           # cost per metre of boundary without wall evidence (in m^2 of area)
    gamma: float = 0.03          # cost per metre of any boundary (prefers simple outlines)
    alpha: float = 2.5           # cost of leaving 1 m^2 of evidence outside, relative to 1 m^2 of empty area inside
    jog: float = 0.12            # jogs shorter than this are removed (m)
    sat_all: float = 4.0         # wall evidence saturates when 1 / sat_all of the height is occupied
    sat_hi: float = 1.3          # ... or 1 / sat_hi of the band above the doors
    closing: float = 1.0         # 1 = offer closing lines at the free ends of walls
    enc_lo: float = 0.60         # enclosure (share of directions that hit a wall) that counts as outside
    enc_hi: float = 0.95         # ... and as inside
    w_enc: float = 0.6           # weight of enclosure against "there are points here"
    free_views: float = 2.0      # photos that must have looked across a spot before it surely belongs to the room
    tall_share: float = 0.35     # share of furniture votes that turns a whole front into furniture
    tall_depth: float = 0.60     # usual depth of wardrobes and fridges (m)
    w_tall: float = 0.40         # room evidence of the floor under them
    w_seg: float = 1.5           # weight of a recognised door or window per metre, relative to a full-height wall
    w_unseen: float = 0.60       # room evidence of an enclosed spot that no photo looked across


# ---------------------------------------------------------------- basics

def voxel_down(xyz, v):
    key = np.floor((xyz - xyz.min(0)) / v).astype(np.int64)
    m = key.max(0) + 1
    _, idx = np.unique(key[:, 0] * m[1] * m[2] + key[:, 1] * m[2] + key[:, 2], return_index=True)
    return idx


def normals_pca(xyz, k):
    _, nn = cKDTree(xyz).query(xyz, k=k, workers=-1)
    q = xyz[nn] - xyz[nn].mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))
    flat = 1 - w[:, 0] / np.maximum(w[:, 1], 1e-12)  # 1 = planar neighbourhood
    return v[:, :, 0], flat


def floor_ceiling(z, bin_m=0.03):
    """Floor / ceiling = densest horizontal layer near the bottom / top of the cloud (beds and tables lie higher)."""
    lo, hi = np.percentile(z, [0.5, 99.5])
    h, e = np.histogram(z, bins=np.arange(lo - 0.15, hi + 0.15 + bin_m, bin_m))
    c = (e[:-1] + e[1:]) / 2
    s = gaussian_filter1d(h.astype(float), 1.0)
    low, high = c < lo + 0.30, c > hi - 0.45
    return float(c[low][np.argmax(s[low])]), float(c[high][np.argmax(s[high])])


def floor_ceiling_oriented(z, nz, bin_m=0.02):
    """The same with normals that point to the camera: floor = lowest strong layer facing up, ceiling = strongest layer
    facing down at least 1.9 m higher (None when no photo shows the ceiling)."""
    def layer(v, lo, hi):
        v = v[(v > lo) & (v < hi)]
        if len(v) < 50:
            return None, 0
        h, e = np.histogram(v, bins=np.arange(lo, hi + bin_m, bin_m))
        g = gaussian_filter1d(h.astype(float), 1.0)
        i = int(np.argmax(g))
        m = np.abs(v - (e[i] + e[i + 1]) / 2) < 0.05
        return float(np.median(v[m])), int(m.sum())

    up, down = z[nz > 0.9], z[nz < -0.9]
    if len(up) < 50:
        return None, None
    lo = np.percentile(up, 2)
    f, _ = layer(up, lo - 0.25, lo + 0.35)
    if f is None:
        return None, None
    c, n = layer(down, f + 1.9, f + 6.0)
    return f, c if n > 0.02 * max(len(up), 1) else None


class Raster:
    def __init__(self, lo, hi, cell, pad=0.6):
        self.lo = np.asarray(lo) - pad
        self.cell = cell
        self.shape = tuple(np.ceil((np.asarray(hi) + pad - self.lo) / cell).astype(int))

    def ij(self, xy):
        return np.clip(((xy - self.lo) / self.cell).astype(int), 0, np.array(self.shape) - 1)

    def centres(self):
        x = self.lo[0] + (np.arange(self.shape[0]) + 0.5) * self.cell
        y = self.lo[1] + (np.arange(self.shape[1]) + 0.5) * self.cell
        return np.meshgrid(x, y, indexing="ij")

    def sample(self, img, xy):
        i = self.ij(xy)
        return img[i[:, 0], i[:, 1]]


# ---------------------------------------------------------------- evidence

N_DIR = 8  # wall evidence is kept per facing direction (45 deg bins) when normals are oriented


def evidence(xyz, floor, ceil, R, P, vert, nrm, oriented, cams=None, view=None, segs=()):
    """wall (N_DIR or 1, x, y) support 0-1 of vertical structure, and room (x, y) 0-1."""
    ij = R.ij(xyz[:, :2])
    z = xyz[:, 2]
    dz = 0.10
    nb = max(int(np.ceil((ceil - floor) / dz)), 6)
    b = np.floor((z - floor) / dz).astype(int)
    ok = (b >= 1) & (b < nb - 1) & vert
    nd = N_DIR if oriented else 1
    k = np.zeros(len(xyz), int)
    if oriented:
        k = np.round(np.arctan2(nrm[:, 1], nrm[:, 0]) / (2 * np.pi / N_DIR)).astype(int) % N_DIR
    hi0 = min(int(2.05 / dz), nb - 3)  # above door height: lintels keep a wall continuous over its doors
    wall = np.zeros((nd, *R.shape), np.float32)
    for d in range(nd):
        m = ok & (k == d)
        occ = np.zeros((*R.shape, nb), bool)
        occ[ij[m, 0], ij[m, 1], b[m]] = True
        occ |= np.roll(occ, 1, 0) | np.roll(occ, 1, 1)  # tolerate half-cell jitter
        wall[d] = np.clip(np.maximum(occ[..., 1:nb - 1].mean(-1) * P.sat_all, occ[..., hi0:nb - 1].mean(-1) * P.sat_hi), 0, 1)
    for q in segs:
        L = np.linalg.norm(q["p1"] - q["p0"])
        c = R.ij(q["p0"] + (q["p1"] - q["p0"]) * np.linspace(0, 1, int(L / R.cell * 2) + 2)[:, None])
        k0 = int(np.round(np.arctan2(q["n"][1], q["n"][0]) / (2 * np.pi / N_DIR))) % N_DIR if oriented else 0
        for a, b2 in ((0, 0), (1, 0), (0, 1)):
            wall[k0, np.minimum(c[:, 0] + a, R.shape[0] - 1), np.minimum(c[:, 1] + b2, R.shape[1] - 1)] = 1.0
    any_pt = np.zeros(R.shape, np.uint8)
    inz = (z > floor - 0.25) & (z < ceil + 0.25)
    any_pt[ij[inz, 0], ij[inz, 1]] = 1
    q = max(int(round(0.20 / R.cell)) | 1, 3)
    pts = cv2.morphologyEx(any_pt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (q, q)))
    pts = cv2.morphologyEx(pts, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32)
    lo, hi = (P.enc_lo, P.enc_hi) if cams is not None else (P.enc_lo - 0.25, P.enc_hi - 0.20)  # no cameras: enclosure is all there is
    e = np.clip((enclosure(wall.max(0), R.cell) - lo) / (hi - lo), 0, 1)
    room = np.clip(P.w_enc * e + (1 - P.w_enc) * pts, 0, 1).astype(np.float32)
    if cams is not None and view is not None:
        seen = np.clip(free_space(xyz, cams, view, R, wall) / P.free_views, 0, 1)
        room = np.clip(np.maximum(P.w_unseen * e, seen), 0, 1).astype(np.float32)
    return wall, room


def enclosure(wall_img, cell, n_dir=32, reach=9.0, down=3):
    """For every cell: share of directions in which a wall is hit within `reach` metres. ~1 inside a room, <= 0.5
    in front of the outside of a straight wall. Works where neither floor nor furniture was photographed."""
    h, w = (s // down + 1 for s in wall_img.shape)
    small = np.zeros((h, w), bool)
    i, j = np.nonzero(wall_img > 0.35)
    small[i // down, j // down] = True
    c = cell * down
    n = int(reach / c)
    hit = np.zeros((h, w), np.float32)
    I, J = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    for a in np.arange(n_dir) * 2 * np.pi / n_dir:
        done = small.copy()
        for k in range(1, n):
            ii, jj = I + int(round(k * np.cos(a))), J + int(round(k * np.sin(a)))
            ok = (ii >= 0) & (ii < h) & (jj >= 0) & (jj < w) & ~done
            if not ok.any():
                break
            done[ok] |= small[ii[ok], jj[ok]]
        hit += done
    hit /= n_dir
    return cv2.resize(hit, (wall_img.shape[1], wall_img.shape[0]), interpolation=cv2.INTER_LINEAR)


def free_space(xyz, cams, view, R, wall=None, per_view=6000, shrink=0.10, stop=0.45):
    """Floor area crossed by camera -> point rays: how many photos saw each cell as empty.

    A ray ends where it meets a wall that faces the camera, even if the photo looks on through a door or a window: the
    strip above the opening is wall evidence too. So the neighbouring room and the street stay outside."""
    cnt = np.zeros(R.shape, np.float32)
    rng = np.random.default_rng(0)
    for v, c in enumerate(cams):
        idx = np.flatnonzero(view == v)
        if not len(idx):
            continue
        idx = rng.choice(idx, min(per_view, len(idx)), replace=False)
        d = xyz[idx, :2] - c[:2]
        L = np.linalg.norm(d, axis=1)
        keep = L > shrink * 2
        d, L = d[keep] / L[keep, None], L[keep] - shrink
        if not len(L):
            continue
        n = max(int(np.ceil(L.max() / R.cell)), 1)
        t = (np.arange(n) + 0.5) * R.cell
        ij = R.ij((c[None, None, :2] + d[:, None] * t[None, :, None]).reshape(-1, 2))
        m = t[None] < L[:, None]
        if wall is not None:
            if len(wall) == 1:
                w = wall[0][ij[:, 0], ij[:, 1]].reshape(m.shape)
            else:  # wall directions that face back to the camera
                a = np.arctan2(-d[:, 1], -d[:, 0]) / (2 * np.pi / N_DIR)
                k0 = np.round(a).astype(int)
                w = np.max([wall[np.repeat((k0 + o) % N_DIR, n), ij[:, 0], ij[:, 1]].reshape(m.shape)
                            for o in (-1, 0, 1)], 0)
            m &= np.cumsum((w > stop) & (t[None] > 0.25), 1) < 1
        hit = np.zeros(R.shape, bool)
        q = ij[m.ravel()]
        hit[q[:, 0], q[:, 1]] = True
        cnt += hit
    return cnt


# ---------------------------------------------------------------- wall directions and lines

def wall_directions(n2, w, max_extra=4):
    """Dominant right-angle frame, then further directions (mod 180 deg) with their own support."""
    th = np.arctan2(n2[:, 1], n2[:, 0])
    # dominant frame: peak of the mod-90 histogram, refined by a local mean
    h, e = np.histogram(np.mod(th, np.pi / 2), bins=180, range=(0, np.pi / 2), weights=w)
    s = gaussian_filter1d(h, 3, mode="wrap")
    c = (e[:-1] + e[1:]) / 2
    t0 = c[np.argmax(s)]
    for tol in (8, 4):
        d = np.angle(np.exp(4j * (th - t0))) / 4
        m = np.abs(d) < np.radians(tol)
        t0 = t0 + np.average(d[m], weights=w[m])
    dirs = [t0, t0 + np.pi / 2]
    # extra directions: histogram mod 180 of what is left
    d = np.abs(np.angle(np.exp(4j * (th - t0))) / 4)
    left = d > np.radians(12)
    if left.sum() > 50:
        h, e = np.histogram(np.mod(th[left], np.pi), bins=180, range=(0, np.pi), weights=w[left])
        s = gaussian_filter1d(h, 2, mode="wrap")
        c = (e[:-1] + e[1:]) / 2
        for _ in range(max_extra):
            i = int(np.argmax(s))
            if s[i] < 3.0 * np.median(s) or s[i] <= 0:
                break
            dirs.append(c[i])
            s[np.abs(np.angle(np.exp(2j * (c - c[i]))) / 2) < np.radians(10)] = 0
    return dirs


def runs(mask, step, gap, min_len):
    """Supported intervals of a boolean profile, closing gaps shorter than `gap`."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > gap / step)
    a = np.r_[idx[0], idx[cut + 1]]
    b = np.r_[idx[cut], idx[-1]]
    return [(i * step, (j + 1) * step) for i, j in zip(a, b) if (j + 1 - i) * step >= min_len]


def extract_lines(xy, n2, w, dirs, P):
    """Greedy line extraction. Returns dicts: normal angle, offset, supported intervals, support length."""
    out = []
    th = np.arctan2(n2[:, 1], n2[:, 0])
    alive = np.ones(len(xy), bool)
    order = [(k, d) for k, d in enumerate(dirs)]
    step = 0.05
    cands = []
    for k, d in order:
        nrm, tan = np.array([np.cos(d), np.sin(d)]), np.array([-np.sin(d), np.cos(d)])
        ok = np.abs(np.angle(np.exp(2j * (th - d))) / 2) < np.radians(20 if k < 2 else 8)
        cands.append((d, nrm, tan, np.flatnonzero(ok)))
    if not any(len(c[3]) for c in cands):
        return out
    while len(out) < P.max_lines:
        best = None
        for ci, (d, nrm, tan, ids) in enumerate(cands):
            ids = ids[alive[ids]]
            if len(ids) < 20:
                continue
            off, pos = xy[ids] @ nrm, xy[ids] @ tan
            o0, p0 = off.min(), pos.min()
            oi, pi = ((off - o0) / 0.02).astype(int), ((pos - p0) / step).astype(int)
            G = np.zeros((oi.max() + 1, pi.max() + 1), np.float32)
            np.add.at(G, (oi, pi), w[ids])
            G = np.minimum(gaussian_filter1d(G, 1.2, axis=0, mode="constant") * 3.0, 1.0)  # cap: length counts, not density
            s = G.sum(1) * step
            j = int(np.argmax(s))
            if best is None or s[j] > best[0]:
                best = (float(s[j]), ci, o0 + (j + 0.5) * 0.02)
        if best is None or best[0] < P.min_support:
            break
        _, ci, o = best
        d, nrm, tan, ids = cands[ci]
        ids = ids[alive[ids]]
        off, pos = xy[ids] @ nrm, xy[ids] @ tan
        near = np.abs(off - o) < P.line_tol
        o = float(np.average(off[near], weights=w[ids][near]))
        near = np.abs(off - o) < P.line_tol
        p0 = pos[near].min()
        prof = np.bincount(((pos[near] - p0) / step).astype(int), weights=w[ids][near])
        iv = [(p0 + a, p0 + b) for a, b in runs(prof > 0.25, step, 0.15, 0.10)]
        alive[ids[near]] = False
        L = sum(b - a for a, b in iv)
        if L >= P.min_support:
            out.append({"angle": float(d), "n": nrm, "t": tan, "o": o, "iv": iv, "len": float(L)})
    return out


def merge_lines(lines, tol=0.05):
    """Parallel lines closer than `tol` become one (the longer one wins)."""
    keep = []
    for l in sorted(lines, key=lambda l: -l["len"]):
        dup = next((k for k in keep if abs(np.dot(k["n"], l["n"])) > 0.999
                    and abs(k["o"] - l["o"] * np.sign(np.dot(k["n"], l["n"]))) < tol), None)
        if dup is None:
            keep.append(dict(l))
        else:
            s = np.sign(np.dot(dup["n"], l["n"]))
            dup["iv"] = dup["iv"] + [tuple(sorted((s * a, s * b))) for a, b in l["iv"]]
            dup["len"] += l["len"]
    return keep


def closing_lines(lines, tol=0.12, min_len=0.5, max_new=40):
    """Where a wall simply ends (its neighbour was never photographed), offer a perpendicular line at that end."""
    new = []
    for l in sorted(lines, key=lambda l: -l["len"]):
        ivs = sorted(l["iv"])
        for a, b in ivs:
            if b - a < min_len:
                continue
            for e in (a, b):
                p = l["n"] * l["o"] + l["t"] * e
                n, o = l["t"], float(p @ l["t"])
                if any(abs(k["n"] @ n) > 0.985 and abs((p @ k["n"]) - k["o"]) < tol for k in lines + new):
                    continue
                new.append({"angle": float(np.arctan2(n[1], n[0])), "n": n, "t": np.array([-n[1], n[0]]), "o": o, "iv": [],
                            "len": 0.0})
                if len(new) >= max_new:
                    return new
    return new


# ---------------------------------------------------------------- cells and minimum cut

def arrangement(lines, bounds):
    """Cells of the full line arrangement, clipped to the bounding box."""
    bb = box(*bounds)
    diag = np.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]) * 1.5
    c = np.array([(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2])
    segs = [LineString(bb.exterior.coords)]
    for l in lines:
        p = l["n"] * l["o"] + l["t"] * (c @ l["t"])
        s = LineString([p - l["t"] * diag, p + l["t"] * diag]).intersection(bb)
        if not s.is_empty and s.length > 0.05:
            segs.append(s)
    return [p for p in polygonize(unary_union(segs)) if p.area > 1e-5]


def line_support(R, wall, a, b, tol):
    """Share of the segment a-b with wall evidence within `tol`: (facing the left side of a->b, facing the right side).
    Without oriented normals both are the same number."""
    L = np.linalg.norm(b - a)
    n = max(int(L / R.cell), 2)
    p = a[None] + (b - a)[None] * ((np.arange(n) + 0.5) / n)[:, None]
    left = np.array([-(b - a)[1], (b - a)[0]]) / max(L, 1e-9)
    offs = np.arange(-tol, tol + 1e-6, R.cell)
    ij = R.ij((p[None] + left * offs[:, None, None]).reshape(-1, 2))
    if len(wall) == 1:
        v = float(wall[0][ij[:, 0], ij[:, 1]].reshape(len(offs), n).max(0).mean())
        return v, v
    out = []
    for nrm in (left, -left):
        c = np.arctan2(nrm[1], nrm[0]) / (2 * np.pi / N_DIR)
        ks = {int(np.floor(c)) % N_DIR, int(np.ceil(c)) % N_DIR, int(round(c)) % N_DIR}
        v = np.max([wall[k][ij[:, 0], ij[:, 1]] for k in ks], 0)
        out.append(float(v.reshape(len(offs), n).max(0).mean()))
    return tuple(out)


def label_cells(cells, R, wall, room, P, cams=None):
    """Minimum cut: 1 = inside. Costs in m^2 (area terms) and beta * m (boundary terms). All cameras of a room stand in
    one connected space: if the cut separates them, the cheapest passage between the parts is fixed as inside."""
    X, Y = R.centres()
    tree = STRtree(cells)
    lab = np.full(R.shape, -1, np.int32)
    for i, c in enumerate(cells):
        x0, y0, x1, y1 = c.bounds
        i0, j0 = R.ij(np.array([[x0, y0]]))[0]
        i1, j1 = R.ij(np.array([[x1, y1]]))[0] + 1
        m = contains_xy(c, X[i0:i1, j0:j1], Y[i0:i1, j0:j1])
        lab[i0:i1, j0:j1][m] = i
    n = len(cells)
    area = np.array([c.area for c in cells])
    m = lab >= 0
    cnt = np.bincount(lab[m], minlength=n)
    ev = np.bincount(lab[m], weights=room[m], minlength=n) / np.maximum(cnt, 1)
    ev[cnt == 0] = 0.0
    cap_in, cap_out = area * ev * P.alpha, area * (1 - ev)  # paid when outside / when inside
    # shared edges
    rows, cols, caps, back, cross = [], [], [], [], []
    ctr = np.array([c.representative_point().coords[0] for c in cells])
    a, b = tree.query(cells, predicate="touches")
    for i, j in zip(a, b):
        if i >= j:
            continue
        s = cells[i].intersection(cells[j])
        if s.length < 1e-3:
            continue
        ci = cj = solid = 0.0  # ci: boundary if i is inside and j outside; cj: the other way round
        for g in getattr(s, "geoms", [s]):
            if g.length < 1e-3 or g.geom_type != "LineString":
                continue
            q = np.array(g.coords)
            for u, v in zip(q[:-1], q[1:]):
                L = np.linalg.norm(v - u)
                sl, sr = line_support(R, wall, u, v, P.line_tol)
                left_is_i = (v - u)[0] * (ctr[i] - u)[1] - (v - u)[1] * (ctr[i] - u)[0] > 0
                si, sj = (sl, sr) if left_is_i else (sr, sl)  # a wall seen from inside faces the inside
                ci += L * (P.beta * (1 - si) + P.gamma)
                cj += L * (P.beta * (1 - sj) + P.gamma)
                solid += L * max(si, sj)
        cross.append(0.05 + 4.0 * solid / s.length + max(0.6 - s.length, 0.0))  # walking from one cell to the next
        rows.append(i), cols.append(j), caps.append(ci), back.append(cj)
    # cells on the outer border are outside by construction
    bx = unary_union(cells).bounds
    border = np.array([c.bounds[0] <= bx[0] + 1e-6 or c.bounds[1] <= bx[1] + 1e-6
                       or c.bounds[2] >= bx[2] - 1e-6 or c.bounds[3] >= bx[3] - 1e-6 for c in cells])
    S, T, K = n, n + 1, 1e5
    rows, cols = np.array(rows, int), np.array(cols, int)
    r = np.r_[rows, cols, np.full(n, S), np.arange(n)].astype(int)
    c = np.r_[cols, rows, np.arange(n), np.full(n, T)].astype(int)

    def cut(fixed):
        ci, co = cap_in.copy(), cap_out + border * 1e3
        ci[fixed], co[fixed] = 1e3, 0.0
        v = np.r_[caps, back, ci, co]
        G = coo_matrix(((v * K).astype(np.int64).clip(0, 2**31 - 2).astype(np.int32), (r, c)), shape=(n + 2, n + 2)).tocsr()
        res = G - maximum_flow(G, S, T).flow
        res.data = np.maximum(res.data, 0)
        res.eliminate_zeros()
        inside = np.zeros(n + 2, bool)
        inside[breadth_first_order(res, S, return_predecessors=False)] = True
        return inside[:n]

    inside = cut([])
    if cams is None or not inside.any():
        return inside, ev
    fixed = []
    home = {int(k) for q in np.asarray(cams)[:, :2] for k in tree.query(Point(*q), predicate="within")}
    enter = np.maximum(cap_out - cap_in, 0.0) + border * 1e3
    W = coo_matrix((np.r_[np.array(cross) + enter[cols], np.array(cross) + enter[rows]], (np.r_[rows, cols], np.r_[cols, rows])), shape=(n, n)).tocsr()
    for _ in range(4):
        k = inside[rows] & inside[cols]
        _, part = connected_components(coo_matrix((np.ones(k.sum()), (rows[k], cols[k])), shape=(n, n)), directed=False)
        groups = sorted({part[h] for h in home if inside[h]}, key=lambda g: -area[(part == g) & inside].sum())
        if len(groups) < 2:
            break
        src = np.flatnonzero((part == groups[0]) & inside)
        d, pred, _ = dijkstra(W, indices=src, return_predecessors=True, min_only=True)
        tgt = np.flatnonzero(np.isin(part, groups[1:]) & inside)
        j = int(tgt[np.argmin(d[tgt])])
        if not np.isfinite(d[j]):
            break
        while j >= 0 and part[j] != groups[0]:
            fixed.append(j)
            j = int(pred[j])
        fixed.append(j)
        inside = cut(sorted({q for q in fixed if q >= 0}))
    return inside, ev


# ---------------------------------------------------------------- polygon clean-up

def simplify_ring(q, ang_tol=1.0):
    """Drop duplicate and collinear vertices."""
    q = [np.asarray(p, float) for p in q]
    changed = True
    while changed and len(q) > 3:
        changed = False
        for i in range(len(q)):
            a, b, c = q[i - 1], q[i], q[(i + 1) % len(q)]
            u, v = b - a, c - b
            lu, lv = np.linalg.norm(u), np.linalg.norm(v)
            if lu < 1e-3 or lv < 1e-3 or abs(u[0] * v[1] - u[1] * v[0]) < np.sin(np.radians(ang_tol)) * lu * lv:
                q.pop(i)
                changed = True
                break
    return np.array(q)


def intersect(p, u, q, v):
    d = u[0] * v[1] - u[1] * v[0]
    if abs(d) < 0.05:
        return None
    w = q - p
    return p + u * ((w[0] * v[1] - w[1] * v[0]) / d)


def remove_jogs(q, min_len):
    """Short edge between two (nearly) parallel edges: slide the shorter neighbour onto the longer one."""
    q = simplify_ring(q)
    for _ in range(200):
        n = len(q)
        if n <= 4:
            break
        L = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
        i = int(np.argmin(L))
        if L[i] >= min_len:
            break
        h, i1, i2 = (i - 1) % n, (i + 1) % n, (i + 2) % n
        a, b, c, d = q[h], q[i], q[i1], q[i2]
        u, v = (b - a) / max(L[h], 1e-9), (d - c) / max(L[i1], 1e-9)
        if abs(u[0] * v[1] - u[1] * v[0]) < 0.17:  # parallel neighbours: a jog
            if L[h] >= L[i1]:  # keep edge a-b, move c-d onto it
                e = q[(i2 + 1) % n]
                x = intersect(a, u, d, (e - d) / max(np.linalg.norm(e - d), 1e-9))
                new = {i2: x if x is not None else d}
            else:
                g = q[(h - 1) % n]
                x = intersect(c, v, a, (a - g) / max(np.linalg.norm(a - g), 1e-9))
                new = {h: x if x is not None else a}
            q = np.array([new.get(k, q[k]) for k in range(n) if k not in (i, i1)])
        else:  # a cut corner: extend both neighbours to their intersection
            x = intersect(a, u, c, v)
            q = np.array([x if k == i and x is not None else q[k] for k in range(n) if k != i1])
        q = simplify_ring(q)
    return q


def refit(q, xy, n2, w, tol=0.10):
    """Move every wall to the weighted median of its own points; rebuild the corners."""
    n = len(q)
    P0, U = [], []
    for i in range(n):
        a, b = q[i], q[(i + 1) % n]
        L = np.linalg.norm(b - a)
        u = (b - a) / max(L, 1e-9)
        nn = np.array([-u[1], u[0]])
        s, o = (xy - a) @ u, (xy - a) @ nn
        m = (s > 0.03) & (s < L - 0.03) & (np.abs(o) < tol) & (np.abs(n2 @ nn) > 0.9)
        if m.sum() > 30:
            k = np.argsort(o[m])
            cw = np.cumsum(w[m][k])
            a = a + nn * o[m][k][np.searchsorted(cw, cw[-1] / 2)]
        P0.append(a), U.append(u)
    out = []
    for i in range(n):
        x = intersect(P0[i - 1], U[i - 1], P0[i], U[i])
        out.append(q[i] if x is None or np.linalg.norm(x - q[i]) > 0.3 else x)
    return np.array(out)


# ---------------------------------------------------------------- main entry

def floor_plan(xyz, normals=None, cams=None, view=None, P=None, debug=False, flags=None, segs=()):
    """xyz (N,3) metres, z up. Optional: normals (N,3) pointing towards the camera that saw the point, cams (V,3)
    camera centres and view (N,) camera index per point. From the photo recognition (deploy/openings.py): flags (N,)
    1 = tall furniture, 2 = seen through an opening; segs = door and window segments, which lie in walls by definition."""
    P = P or Params()
    t0 = time.time()
    idx = voxel_down(xyz, P.voxel)
    xyz = xyz[idx].astype(np.float64)
    view = None if view is None else np.asarray(view)[idx]
    floor, ceil = floor_ceiling(xyz[:, 2])
    oriented, ceiling_seen = normals is not None, True
    if oriented:
        f2, c2 = floor_ceiling_oriented(xyz[:, 2], np.asarray(normals)[idx][:, 2])
        floor = f2 if f2 is not None else floor
        ceiling_seen = c2 is not None
        ceil = c2 if ceiling_seen else max(float(np.percentile(xyz[:, 2], 99.0)), floor + 2.0)
        nrm, flat = np.asarray(normals)[idx].astype(np.float64), np.ones(len(xyz))
    else:
        nrm, flat = normals_pca(xyz, P.normal_k)
    z = xyz[:, 2]
    vert = (np.abs(nrm[:, 2]) < 0.25) & (np.hypot(nrm[:, 0], nrm[:, 1]) > 0.5) & (flat > 0.6) & (z > floor + 0.15) & (z < ceil - 0.08)
    R = Raster(np.percentile(xyz[:, :2], 0.05, 0), np.percentile(xyz[:, :2], 99.95, 0), P.cell)
    tall = None
    if flags is not None:
        flags = np.asarray(flags)[idx].copy()
        # furniture fronts as a whole: a 15 cm neighbourhood facing the same way follows the majority of its votes
        i = np.flatnonzero(vert)
        ij = R.ij(xyz[i, :2])
        k = np.round(np.arctan2(nrm[i, 1], nrm[i, 0]) / (np.pi / 2)).astype(int) % 4
        t, a = np.zeros((4, *R.shape), np.float32), np.zeros((4, *R.shape), np.float32)
        np.add.at(a, (k, ij[:, 0], ij[:, 1]), 1), np.add.at(t, (k, ij[:, 0], ij[:, 1]), (flags[i] == 1).astype(np.float32))
        q = max(int(round(0.15 / R.cell)) | 1, 3)
        t, a = (np.stack([cv2.boxFilter(x, -1, (q, q), normalize=False) for x in y]) for y in (t, a))
        maj = t[k, ij[:, 0], ij[:, 1]] > P.tall_share * a[k, ij[:, 0], ij[:, 1]]
        flags[i[maj]] = 1
        tall = vert & (flags == 1)
        vert &= flags == 0
    wall, room = evidence(xyz, floor, ceil, R, P, vert, nrm, oriented, cams, view, segs)
    if tall is not None and tall.any():  # the floor under a wardrobe belongs to the room
        c, n = xyz[tall, :2], nrm[tall, :2]
        d = np.arange(0.0, P.tall_depth, R.cell)
        ij = R.ij((c[:, None] - n[:, None] * d[None, :, None]).reshape(-1, 2))
        fill = np.zeros(R.shape, np.uint8)
        fill[ij[:, 0], ij[:, 1]] = 1
        fill = cv2.morphologyEx(fill, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        room = np.where(fill > 0, np.maximum(room, P.w_tall), room).astype(np.float32)
    wxy = xyz[vert, :2]
    n2 = nrm[vert, :2] / np.maximum(np.linalg.norm(nrm[vert, :2], axis=1, keepdims=True), 1e-9)
    H = max(ceil - floor, 1.5)
    w = np.where(z[vert] > floor + 1.9, 2.0, 1.0) * P.voxel / H * 1.5  # a full-height wall column sums to ~1.5+
    if len(segs):  # a door or window counts like a full-height piece of wall
        for q in segs:
            m = max(int(np.linalg.norm(q["p1"] - q["p0"]) / P.voxel), 2)
            wxy = np.r_[wxy, q["p0"] + (q["p1"] - q["p0"]) * ((np.arange(m) + 0.5) / m)[:, None]]
            n2, w = np.r_[n2, np.repeat(q["n"][None], m, 0)], np.r_[w, np.full(m, P.w_seg * P.voxel)]
    dirs = wall_directions(n2, w) if len(wxy) else []
    lines = merge_lines(extract_lines(wxy, n2, w, dirs, P))
    if P.closing:
        lines = lines + closing_lines(lines)
    b = [R.lo[0], R.lo[1], R.lo[0] + R.shape[0] * R.cell, R.lo[1] + R.shape[1] * R.cell]
    cells = arrangement(lines, b)
    inside, ev = label_cells(cells, R, wall, room, P, cams)
    poly = None
    if inside.any():
        u = unary_union([c.buffer(1e-4, join_style="mitre") for c, k in zip(cells, inside) if k])
        parts = list(u.geoms) if isinstance(u, MultiPolygon) else [u]
        if cams is not None and len(parts) > 1:
            score = [sum(p.buffer(0.1).contains(Point(*c[:2])) for c in cams) + 1e-3 * p.area for p in parts]
        else:
            score = [p.area for p in parts]
        ring = np.array(parts[int(np.argmax(score))].exterior.coords)[:-1]
        ring = remove_jogs(ring, P.jog)
        for _ in range(2):
            new = simplify_ring(refit(ring, wxy, n2, w))
            if len(new) >= 3 and Polygon(new).is_valid:
                ring = new
        ring = remove_jogs(ring, P.jog)
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
            poly = max(poly.geoms, key=lambda g: g.area) if isinstance(poly, MultiPolygon) else poly
    ring = np.zeros((0, 2)) if poly is None or poly.is_empty else np.array(poly.exterior.coords)[:-1]
    inner = partitions(ring, lines, xyz[vert, :2], nrm[vert, :2] / np.maximum(np.linalg.norm(nrm[vert, :2], axis=1, keepdims=True), 1e-9), z[vert], floor, ceil)
    out = {"partitions": inner, "polygon": [] if poly is None or poly.is_empty else np.round(np.array(poly.exterior.coords)[:-1], 4).tolist(),
           "area_m2": 0.0 if poly is None else float(poly.area), "floor_z": floor, "ceiling_z": ceil,
           "ceiling_height_m": ceil - floor, "ceiling_seen": ceiling_seen, "n_lines": len(lines), "n_cells": len(cells), "seconds": time.time() - t0,
           "params": asdict(P)}
    if debug:
        out["_debug"] = {"R": R, "wall": wall, "wall_s": wall.max(0), "room": room, "lines": lines,
                         "cells": cells, "inside": inside, "wxy": wxy, "n2": n2, "w": w}
    return out


def partitions(poly, lines, xy, n2, z, floor, ceil, min_len=0.5, tol=0.05, step=0.05, cover=0.6):
    """Full-height walls that end inside the room (they do not change its outline): line segments [[p0, p1], ...].
    Both the band above furniture and the band below it must be filled; fronts parallel to a wall within 75 cm are cupboards."""
    P = Polygon(poly)
    if not len(poly) or not P.is_valid:
        return []
    ring = np.asarray(poly, float)
    A, B = ring, np.roll(ring, -1, 0)
    T = (B - A) / np.maximum(np.linalg.norm(B - A, axis=1), 1e-9)[:, None]
    zr = (z - floor) / (ceil - floor)
    out = []
    for ln in lines:
        n, o = np.asarray(ln["n"], float), float(ln["o"])
        t = np.array([-n[1], n[0]])
        m = (np.abs(xy @ n - o) < tol) & (np.abs(n2 @ n) > 0.9)
        if m.sum() < 50 or np.ptp(xy[m] @ t) < min_len or max(np.abs(T @ t).max(), np.abs(T @ n).max()) < 0.998:
            continue
        s = xy[m] @ t
        lo = s.min()
        k = ((s - lo) / step).astype(int)
        nb = k.max() + 1
        nz = 8  # height bands; full height = most of them, and the top one, are hit
        occ = np.zeros((nb, nz), bool)
        occ[k, np.clip((zr[m] * nz).astype(int), 0, nz - 1)] = True
        occ = np.stack([np.convolve(occ[:, j], np.ones(3), "same") > 0 for j in range(nz)], 1)
        full = (occ[:, 1:].mean(1) >= cover) & occ[:, -2:].any(1)
        c = lo + (np.arange(nb) + 0.5) * step
        q = n * o + t * c[:, None]
        inside = np.array([P.contains(Point(*x)) and P.exterior.distance(Point(*x)) > 0.15 for x in q])
        for a, b in runs(full & inside, step, 0.15, min_len):
            p0, p1 = n * o + t * (lo + a), n * o + t * (lo + b)
            mid = (p0 + p1) / 2
            near = [w for w in range(len(ring)) if abs(T[w] @ t) > 0.95 and abs((mid - A[w]) @ np.array([-T[w][1], T[w][0]])) < 0.75
                    and min((B[w] - A[w]) @ T[w], max((p0 - A[w]) @ T[w], (p1 - A[w]) @ T[w])) - max(0, min((p0 - A[w]) @ T[w], (p1 - A[w]) @ T[w])) > 0.3]
            if not near:
                out.append([p0, p1])
    keep = []  # both faces of one partition -> its middle
    for p0, p1 in sorted(out, key=lambda x: -np.linalg.norm(x[1] - x[0])):
        t = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.array([-t[1], t[0]])
        for g in keep:
            if abs(g["t"] @ t) > 0.97 and abs((p0 - g["p0"]) @ g["n"]) < 0.35:
                g["off"].append(float((p0 + p1 - 2 * g["p0"]) @ g["n"] / 2))
                break
        else:
            keep.append(dict(p0=p0, p1=p1, t=t, n=n, off=[0.0]))
    return [np.round([g["p0"] + g["n"] * (min(g["off"]) + max(g["off"])) / 2, g["p1"] + g["n"] * (min(g["off"]) + max(g["off"])) / 2], 4).tolist() for g in keep]


def load_views(path, up=None, step=4, ar=None):
    """views.npz from deploy/recon.py --save-views -> z-up points, camera-facing normals, camera centres, view index,
    and the 4x4 world -> plan transform. `up`: gravity direction in the world frame (an AR session knows it).
    `ar`: {photo name: {"cam2world"}} in metres with z up: every photo's points are put at its AR pose instead of the
    pose the model estimated (the model sometimes shifts single photos by several centimetres on blank walls)."""
    d = np.load(path)
    pts, keep, c2w = d["pts"].astype(np.float64), d["keep"], d["cam2world"].copy()
    if ar is not None:
        A = np.stack([np.asarray(ar[str(n)]["cam2world"], float) for n in d["names"]])
        for v in range(len(pts)):
            q = (pts[v] - c2w[v][:3, 3]) @ c2w[v][:3, :3]
            pts[v] = q @ A[v][:3, :3].T + A[v][:3, 3]
        c2w = A
        up = np.array([0, 0, 1.0]) if up is None else up
    X, N, V = [], [], []
    for v in range(len(pts)):
        p = pts[v]
        k = 3  # pixels: central differences over +-k
        gx, gy = np.zeros_like(p), np.zeros_like(p)
        gx[:, k:-k] = p[:, 2 * k:] - p[:, :-2 * k]
        gy[k:-k] = p[2 * k:] - p[:-2 * k]
        n = np.cross(gy, gx)
        c = c2w[v][:3, 3]
        dist = np.linalg.norm(p - c, axis=-1)
        ln = np.linalg.norm(n, axis=-1)
        jump = np.maximum(np.linalg.norm(gx, axis=-1), np.linalg.norm(gy, axis=-1))
        ok = keep[v] & (ln > 1e-12) & (jump < 0.12 * np.maximum(dist, 0.3))  # no normals across depth edges
        n /= np.maximum(ln, 1e-12)[..., None]
        n *= np.sign(((c - p) * n).sum(-1, keepdims=True))
        m = np.zeros_like(ok)
        m[::step // 2, ::step // 2] = True
        m &= ok
        X.append(p[m]), N.append(n[m]), V.append(np.full(m.sum(), v))
    X, N, V = np.concatenate(X), np.concatenate(N), np.concatenate(V)
    if up is None:
        up = -c2w[:, :3, 1].mean(0)  # cameras are held roughly upright; refined with floor and ceiling below
        up /= np.linalg.norm(up)
        for tol in (0.85, 0.95, 0.98):
            h = np.abs(N @ up) > tol
            if h.sum() > 200:
                up = (N[h] * np.sign(N[h] @ up)[:, None]).mean(0)
                up /= np.linalg.norm(up)
    zc = np.array([0, 0, 1.0])
    a, c = np.cross(up, zc), float(up @ zc)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    Rz = np.eye(3) + K + K @ K / (1 + c) if c > -0.999 else np.diag([1.0, -1.0, -1.0])
    X = X @ Rz.T
    f, _ = floor_ceiling(X[:, 2])
    T = np.eye(4)
    T[:3, :3], T[2, 3] = Rz, -f
    X[:, 2] -= f
    return X, N @ Rz.T, c2w[:, :3, 3] @ Rz.T + [0, 0, -f], V, T


def load_ply(path):
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"].data
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64), v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", help="z-up cloud (.ply)")
    ap.add_argument("--views", help="views.npz from deploy/recon.py --save-views (better: knows who saw what)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.views:
        xyz, nrm, cams, view, T = load_views(a.views)
        r = floor_plan(xyz, nrm, cams, view)
        r["world_to_plan"] = T.tolist()
    else:
        r = floor_plan(load_ply(a.points)[0])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(r, indent=1))
    print(f"{len(r['polygon'])} walls, {r['area_m2']:.1f} m2, ceiling {r['ceiling_height_m']:.2f} m, {r['seconds']:.2f} s")


if __name__ == "__main__":
    main()
