"""Floor-plan metrics: predicted room outline vs a reference outline (both polygons in metres, same frame).

  iou                 area overlap of the two outlines
  area_err            relative area error
  b_p / b_r / b_f1    boundary precision / recall / F1 at 5, 10 and 20 cm: share of outline length that has the other
                      outline within that distance *and* roughly parallel (30 deg), so crossing walls do not count
  b_med               median distance from the reference outline to the predicted one (m)
  corner_f1           corners matched one-to-one within 10 / 20 cm
  n_pred / n_gt       number of walls
Passing `cloud_xy` adds *_seen variants that only use reference walls with points nearby: an outline that was
never photographed cannot be measured by any method.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import Polygon


def ring_samples(q, step=0.02):
    q = np.asarray(q, float)
    P, T = [], []
    for a, b in zip(q, np.roll(q, -1, 0)):
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        n = max(int(round(L / step)), 1)
        t = (np.arange(n) + 0.5) / n
        P.append(a + (b - a) * t[:, None])
        T.append(np.repeat(((b - a) / L)[None], n, 0))
    return np.concatenate(P), np.concatenate(T)


def directed(PA, TA, PB, TB, cap=1.0):
    """Distance from each sample of A to the nearest roughly parallel sample of B (capped)."""
    k = min(200, len(PB))
    d, i = cKDTree(PB).query(PA, k=k, distance_upper_bound=cap)
    d, i = d.reshape(len(PA), -1), i.reshape(len(PA), -1)
    ok = np.isfinite(d)
    par = np.zeros_like(d, bool)
    r, c = np.nonzero(ok)
    par[r, c] = np.abs((TA[r] * TB[i[r, c]]).sum(1)) > np.cos(np.radians(30))
    return np.where(ok & par, d, cap).min(1)


def clean(q):
    p = Polygon(q)
    if not p.is_valid:
        p = p.buffer(0)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
    return p


def score(pred, gt, cloud_xy=None):
    G = clean(gt)
    out = {"n_gt": len(gt), "n_pred": len(pred)}
    if len(pred) < 3:
        out.update(iou=0.0, area_err=-1.0, b_med=1.0, corner_f1_10=0.0, corner_f1_20=0.0)
        for t in (5, 10, 20):
            out.update({f"b_p_{t}": 0.0, f"b_r_{t}": 0.0, f"b_f1_{t}": 0.0, f"b_r_seen_{t}": 0.0, f"b_f1_seen_{t}": 0.0})
        return out
    Q = clean(pred)
    out["iou"] = float(Q.intersection(G).area / Q.union(G).area)
    out["area_err"] = float(Q.area / G.area - 1)
    PG, TG = ring_samples(gt)
    PP, TP = ring_samples(pred)
    dr, dp = directed(PG, TG, PP, TP), directed(PP, TP, PG, TG)
    out["b_med"] = float(np.median(dr))
    seen = None
    if cloud_xy is not None:
        seen = cKDTree(cloud_xy).query(PG, distance_upper_bound=0.30)[0] < 0.30
        out["seen"] = float(seen.mean())
        out["b_med_seen"] = float(np.median(dr[seen])) if seen.any() else 1.0
    f1 = lambda p, r: 0.0 if p + r == 0 else 2 * p * r / (p + r)
    for t in (5, 10, 20):
        p, r = float((dp <= t / 100).mean()), float((dr <= t / 100).mean())
        out.update({f"b_p_{t}": p, f"b_r_{t}": r, f"b_f1_{t}": f1(p, r)})
        if seen is not None:
            rs = float((dr[seen] <= t / 100).mean()) if seen.any() else 0.0
            out.update({f"b_r_seen_{t}": rs, f"b_f1_seen_{t}": f1(p, rs)})
    D = np.linalg.norm(np.asarray(gt)[:, None] - np.asarray(pred)[None], axis=2)
    for t in (10, 20):
        C = np.where(D <= t / 100, D, 1e3)
        i, j = linear_sum_assignment(C)
        tp = int((C[i, j] < 1e3).sum())
        out[f"corner_f1_{t}"] = 2 * tp / (len(gt) + len(pred))
    return out


def summary(rows, keys=("iou", "area_err", "b_f1_10", "b_f1_20", "b_f1_seen_10", "b_f1_seen_20", "b_med", "b_med_seen",
                        "corner_f1_20")):
    out = {"n": len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], float)
        if len(v):
            out[k] = {"mean": float(v.mean()), "median": float(np.median(v))}
            if k == "area_err":
                out[k] = {"abs_median": float(np.median(np.abs(v))), "abs_mean": float(np.abs(v).mean())}
    return out
