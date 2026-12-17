"""Room size from photos vs laser-scan ground truth (physical truth, not human annotation).

Ground truth
  ScanNet++ v2  laser mesh with per-vertex semantics: gravity = floor-plane normal, yaw from wall-face normals,
                length / width = 0.5-99.5 percentile extent of *wall* vertices, ceiling = median(ceiling) - median(floor)
  ETH3D office  no semantic mesh: the laser depth maps of all 26 photos are fused into a cloud (mapa env, needs EXR),
                aligned like our own clouds; length / width = 1-99 percentile extent, ceiling = densest layer
                in the top third above the floor (see ceiling_from_z); same method for the photo clouds
Predictions (from scripts/run_room_size.sh)
  cloud   the photo point cloud (MapAnything-Apache, 16 photos) after our gravity/Manhattan alignment, 1-99 percentiles
  layout  SpatialLM's walls (greedy decoding): bounding box of the walls + wall height
Long and short side are compared after sorting (the two frames' x/y need not correspond).

  OPENCV_IO_ENABLE_OPENEXR=1 envs/mapa/bin/python scripts/eval_room_size.py --fuse-eth3d office   # once
  envs/spatiallm/bin/python scripts/eval_room_size.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mapa_bench"
OUT = ROOT / "results" / "room_size"


def rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def yaw_from_normals(n, w=None):
    """Manhattan yaw from horizontal normals (4-theta circular mean)."""
    th = np.arctan2(n[:, 1], n[:, 0])
    w = np.ones(len(th)) if w is None else w
    return np.angle(np.sum(w * np.exp(4j * th))) / 4


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def gt_scannetpp(scene):
    ply = PlyData.read(str(DATA / "scannetppv2" / scene / "labeled_mesh.ply"))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    lab = np.asarray(v["semantic_class_id"])
    faces = np.stack(ply["face"].data["vertex_indices"])
    wall, floor, ceil = lab == 1, lab == 2, lab == 3
    # gravity = normal of the least-squares floor plane, pointing to the ceiling. (A first version used
    # median(ceiling) - median(floor); when the ceiling is only partly scanned that vector tilts by up to 16 deg
    # and inflates / shrinks the extents by 5-10 %.)
    F = xyz[floor] - xyz[floor].mean(0)
    up = np.linalg.svd(F[::5], full_matrices=False)[2][-1]
    if up @ (np.median(xyz[ceil], 0) - np.median(xyz[floor], 0)) < 0:
        up = -up
    R = rot_a_to_b(up, np.array([0, 0, 1.0]))
    xyz = xyz @ R.T
    wf = faces[wall[faces].all(1)]
    n = np.cross(xyz[wf[:, 1]] - xyz[wf[:, 0]], xyz[wf[:, 2]] - xyz[wf[:, 0]])
    h = np.linalg.norm(n[:, :2], axis=1)
    keep = h > 1e-9
    yaw = yaw_from_normals(n[keep] / h[keep, None], h[keep])
    xyz = xyz @ rot_z(-yaw).T
    lo, hi = np.percentile(xyz[wall, :2], 0.5, 0), np.percentile(xyz[wall, :2], 99.5, 0)
    return {"extent_m": sorted((hi - lo).tolist(), reverse=True),
            "ceiling_m": float(np.median(xyz[ceil, 2]) - np.median(xyz[floor, 2])),
            "method": "laser mesh, labelled wall/floor/ceiling vertices"}


def fuse_eth3d(scene, stride=12):
    """Laser depth of every photo -> one world-frame cloud (+ cameras in our cameras.json format)."""
    import cv2

    meta = json.loads((DATA / "eth3d" / scene / "scene_meta.json").read_text())
    pts, cams = [], {}
    for f in meta["frames"]:
        d = cv2.imread(str(DATA / "eth3d" / scene / f["depth"]), cv2.IMREAD_UNCHANGED)
        d = d if d.ndim == 2 else d[..., 0]
        d = d[::stride, ::stride].astype(np.float64)
        vv, uu = np.mgrid[0:d.shape[0], 0:d.shape[1]] * stride
        ok = np.isfinite(d) & (d > 0)
        x = (uu[ok] - f["cx"]) / f["fl_x"] * d[ok]
        y = (vv[ok] - f["cy"]) / f["fl_y"] * d[ok]
        c2w = np.array(f["transform_matrix"], dtype=np.float64)
        pts.append(np.stack([x, y, d[ok]], 1) @ c2w[:3, :3].T + c2w[:3, 3])
        cams[f["frame_name"]] = {"cam2world": c2w.tolist()}
    xyz = np.concatenate(pts)
    out = OUT / f"eth3d_{scene}"
    out.mkdir(parents=True, exist_ok=True)
    el = np.zeros(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    el["x"], el["y"], el["z"] = xyz.T
    el["red"] = el["green"] = el["blue"] = 128
    PlyData([PlyElement.describe(el, "vertex")]).write(str(out / "gt_points.ply"))
    (out / "gt_cameras.json").write_text(json.dumps(cams))
    print(f"fused {len(xyz)} laser points from {len(cams)} views -> {out}")


def camera_scale(room_dir, ds, scene):
    """Global scale of the reconstruction: similarity-align the predicted camera centres to the ground-truth ones
    (Umeyama); returns predicted / true size (1.0 = perfect metric scale)."""
    cams = json.loads((room_dir / "recon" / "cameras.json").read_text())
    meta = json.loads((DATA / ds / scene / "scene_meta.json").read_text())
    gt = {Path(f["file_path"]).name: np.array(f["transform_matrix"], dtype=np.float64)[:3, 3] for f in meta["frames"]}
    names = [n for n in cams if n in gt]
    if len(names) < 3:
        return None
    P = np.array([np.array(cams[n]["cam2world"])[:3, 3] for n in names])
    Q = np.array([gt[n] for n in names])
    X, Y = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Y.T @ X / len(P))
    d = np.sign(np.linalg.det(U @ Vt))
    s = (S[0] + S[1] + d * S[2]) / ((X ** 2).sum() / len(P))  # Q ~ s R P + t
    return float(1 / s)


def ceiling_from_z(z, bin_m=0.05):
    """Floor = 1st percentile (the aligner already puts it at z=0); ceiling = densest 5 cm layer in the top third
    of the height range (a percentile would catch the few points above the ceiling: lamps, noise)."""
    z0, z1 = np.percentile(z, [1, 99.9])
    top = z[z > z0 + (z1 - z0) * 2 / 3]
    h, e = np.histogram(top, bins=np.arange(top.min(), top.max() + bin_m, bin_m))
    return float(e[np.argmax(h)] + bin_m / 2 - z0)


def cloud_dims(points_ply):
    v = PlyData.read(str(points_ply))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    lo, hi = np.percentile(xyz[:, :2], 1, 0), np.percentile(xyz[:, :2], 99, 0)
    return {"extent_m": sorted((hi - lo).tolist(), reverse=True), "ceiling_m": ceiling_from_z(xyz[:, 2])}


def gt_eth3d(scene):
    import open3d as o3d

    sys.path.insert(0, str(ROOT))
    from deploy.layout import align_point_cloud

    d = OUT / f"eth3d_{scene}"
    pcd = o3d.io.read_point_cloud(str(d / "gt_points.ply"))
    pcd, _ = align_point_cloud(pcd, json.loads((d / "gt_cameras.json").read_text()))
    o3d.io.write_point_cloud(str(d / "gt_points_aligned.ply"), pcd)
    g = cloud_dims(d / "gt_points_aligned.ply")
    g["method"] = "fused laser depth of the 26 photos (no semantics), percentile extents"
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuse-eth3d")
    ap.add_argument("--dir", default=str(OUT), help="results folder with one sub-folder per room")
    ap.add_argument("--title", default="16 photos each, MapAnything-Apache -> SpatialLM greedy")
    a = ap.parse_args()
    out = Path(a.dir)
    if a.fuse_eth3d:
        fuse_eth3d(a.fuse_eth3d)
        return
    rows = []
    for d in sorted(out.glob("*_*")):
        if not d.is_dir() or not (d / "layout" / "summary.json").exists():
            continue
        ds, scene = d.name.split("_", 1)
        try:
            gt = gt_scannetpp(scene) if ds == "scannetppv2" else gt_eth3d(scene)
        except Exception as e:  # missing ground truth
            print("skip", d.name, repr(e)[:120])
            continue
        lay = json.loads((d / "layout" / "summary.json").read_text())
        meta = json.loads((d / "recon" / "meta.json").read_text())
        pred = {"cloud": cloud_dims(d / "layout" / "points_aligned.ply"),
                "layout": {"extent_m": sorted(lay["room_extent_m"] or [0, 0], reverse=True),
                           "ceiling_m": lay["ceiling_height_m"] or 0.0}}
        r = {"room": d.name, "dataset": ds, "n_photos": meta.get("num_images"), "gt": gt, "pred": pred, "err": {},
             "camera_scale": camera_scale(d, ds, scene)}
        for k, p in pred.items():
            e = [p["extent_m"][i] - gt["extent_m"][i] for i in range(2)]
            r["err"][k] = {"long_m": e[0], "short_m": e[1], "ceiling_m": p["ceiling_m"] - gt["ceiling_m"],
                           "long_rel": e[0] / gt["extent_m"][0], "short_rel": e[1] / gt["extent_m"][1]}
        rows.append(r)
    if not rows:
        print("no rooms evaluated yet")
        return
    summ = {"n_rooms": len(rows), "stages": {}}
    for k in ("cloud", "layout"):
        side = np.abs([[r["err"][k]["long_m"], r["err"][k]["short_m"]] for r in rows]).ravel()
        rel = np.abs([[r["err"][k]["long_rel"], r["err"][k]["short_rel"]] for r in rows]).ravel()
        ce = np.abs([r["err"][k]["ceiling_m"] for r in rows])
        summ["stages"][k] = {"side_abs_err_m_median": float(np.median(side)), "side_abs_err_m_max": float(side.max()),
                             "side_rel_err_median": float(np.median(rel)),
                             "sides_within_5cm": float(np.mean(side <= 0.05)),
                             "sides_within_10cm": float(np.mean(side <= 0.10)),
                             "ceiling_abs_err_m_median": float(np.median(ce))}
    cs = np.array([r["camera_scale"] for r in rows if r["camera_scale"]])
    summ["camera_scale"] = {"abs_err_median": float(np.median(np.abs(cs - 1))), "abs_err_max": float(np.abs(cs - 1).max()),
                            "within_3pct": float(np.mean(np.abs(cs - 1) <= 0.03))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"summary": summ, "rooms": rows}, indent=1))
    L = [f"Room size vs laser scan, {len(rows)} rooms ({a.title})\n",
         "| room | laser L x W, ceiling (m) | photo cloud L x W, ceiling | SpatialLM layout L x W, ceiling | camera scale |",
         "|---|---|---|---|---|"]
    f = lambda d: f"{d['extent_m'][0]:.2f} x {d['extent_m'][1]:.2f}, {d['ceiling_m']:.2f}"
    for r in rows:
        cs = "—" if r["camera_scale"] is None else f"{r['camera_scale']:.3f}"
        L.append(f"| {r['room']} | {f(r['gt'])} | {f(r['pred']['cloud'])} | {f(r['pred']['layout'])} | {cs} |")
    L += ["", "| stage | side error median | side error max | sides within 5 cm | within 10 cm | ceiling error median |",
          "|---|---|---|---|---|---|"]
    for k, s in summ["stages"].items():
        L.append(f"| {k} | {s['side_abs_err_m_median'] * 100:.1f} cm ({s['side_rel_err_median']:.1%}) | "
                 f"{s['side_abs_err_m_max'] * 100:.0f} cm | {s['sides_within_5cm']:.0%} | {s['sides_within_10cm']:.0%} | "
                 f"{s['ceiling_abs_err_m_median'] * 100:.1f} cm |")
    c = summ["camera_scale"]
    L += ["", f"camera scale (predicted / true, from camera centres): median |error| {c['abs_err_median']:.1%}, "
              f"max {c['abs_err_max']:.1%}, {c['within_3pct']:.0%} of rooms within 3 %"]
    (out / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
