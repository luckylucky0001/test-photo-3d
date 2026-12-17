"""Data for the "what would it look like" visuals: a sample sofa swapped in for the ETH3D office's sofa.

Uses only what the pipeline produced for that room (results/room_size_ar/eth3d_office: 16 photos ->
MapAnything-Apache + simulated AR poses -> SpatialLM layout), never the laser scan.

Writes
  viewer/data/scene.json      point cloud (2 cm voxels), layout, product placement, fit verdict, clearances
  <scratch>/scene_dense.json  the same at 1 cm, used only as the depth occluder when compositing photos
  <scratch>/<photo>.jpg + cams.json   photos at 2048 px and their cameras, for viewer/composite.html

Run:  envs/spatiallm/bin/python scripts/make_visuals.py [--scratch DIR]
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
from fitcheck import _interior_normal, fit_verdict, floor_polygon, occupancy_obstacles  # noqa: E402
from shapely.ops import nearest_points  # noqa: E402

RUN = ROOT / "results/room_size_ar/eth3d_office"
PHOTOS = ROOT / "data/mapa_bench/eth3d/office/images"
COMPOSITE_PHOTOS = ["DSC_0243", "DSC_0222", "DSC_0221"]

# sample product: a two-seat sofa, swapped in for the existing one (same corner, back against the left wall)
PRODUCT = {"name_en": "Two-seat sofa", "name_zh": "双人沙发", "L": 1.60, "W": 0.94, "H": 0.82}
WALL_GAP = 0.02  # the sofa's back stands 2 cm off the wall


def voxel(xyz, rgb, lab, size):
    key = np.floor(xyz / size).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    n = len(first)
    cnt = np.bincount(inv, minlength=n)[:, None]
    pos = np.zeros((n, 3)); np.add.at(pos, inv, xyz)
    col = np.zeros((n, 3)); np.add.at(col, inv, rgb)
    return pos / cnt, col / cnt, lab[first]


def pack(xyz, rgb, lab):
    q = np.round(xyz * 1000).astype(np.int16)  # mm, room is < 6 m across
    c = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
    return {"n": int(len(q)), "xyz_mm_int16": base64.b64encode(q.tobytes()).decode(),
            "rgb_uint8": base64.b64encode(c.tobytes()).decode(),
            "label_uint8": base64.b64encode(lab.astype(np.uint8).tobytes()).decode()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="/tmp/recon-bench-visuals")
    a = ap.parse_args()
    scratch = Path(a.scratch); scratch.mkdir(parents=True, exist_ok=True)

    pc = o3d.io.read_point_cloud(str(RUN / "layout/points_aligned.ply"))
    xyz, rgb = np.asarray(pc.points), np.asarray(pc.colors)
    summary = json.loads((RUN / "layout/summary.json").read_text())
    T = np.loadtxt(RUN / "layout/align_transform.txt")  # recon frame -> layout frame (z up, floor z = 0)
    walls = summary["walls"]
    floor = floor_polygon(walls)
    old = next(o for o in summary["objects"] if o["class"] == "sofa")
    # the sofa's wall: the longest wall running along y at the smallest x
    left = max((w for w in walls if abs(w["a"][0] - w["b"][0]) < 1e-6),
               key=lambda w: (-round(w["a"][0], 2), abs(w["a"][1] - w["b"][1])))
    x_wall = left["a"][0]

    # the existing sofa, measured from the points (SpatialLM's box is only the starting point)
    oc, (oL, oW, _) = np.array(old["center"]), old["size_m"]
    box = ((xyz[:, 0] > oc[0] - oW / 2 - 0.15) & (xyz[:, 0] < oc[0] + oW / 2 + 0.10)
           & (xyz[:, 1] > oc[1] - oL / 2 - 0.15) & (xyz[:, 1] < oc[1] + oL / 2 + 0.15)
           & (xyz[:, 2] > 0.03) & (xyz[:, 2] < 1.1))
    sofa_pts = xyz[box & (xyz[:, 0] > x_wall + 0.06)]
    old_front = float(np.percentile(sofa_pts[:, 0], 99.5))
    old_end = float(np.percentile(sofa_pts[:, 1], 0.5))
    old_top = float(np.percentile(sofa_pts[:, 2], 99.5))

    L, W, H = PRODUCT["L"], PRODUCT["W"], PRODUCT["H"]
    back = x_wall + WALL_GAP
    y0 = old_end - 0.04  # cover the visible end of the old sofa
    place = {"x0": back, "x1": back + W, "y0": y0, "y1": y0 + L, "yaw_deg": 0,
             "note": "sofa local axes: length along +y, depth along +x (back at x0), up z"}
    foot = Polygon([(back, y0), (back + W, y0), (back + W, y0 + L), (back, y0 + L)])

    # labels: 0 = room, 1..n = near wall k-1, 200 = ceiling, 250 = existing sofa (hidden in "after")
    lab = np.zeros(len(xyz), np.uint8)
    for k, w in enumerate(walls):
        p0, p1 = np.array(w["a"]), np.array(w["b"])
        d = p1 - p0; length = np.linalg.norm(d); u = d / length; nrm = np.array([-u[1], u[0]])
        rel = xyz[:, :2] - p0
        s = rel @ u; off = np.abs(rel @ nrm)
        lab[(off < 0.08) & (s > -0.1) & (s < length + 0.1)] = k + 1
    lab[xyz[:, 2] > summary["ceiling_height_m"] - 0.3] = 200
    in_old = (box & (xyz[:, 0] < back + W + 0.03) & (xyz[:, 1] > y0 - 0.03) & (xyz[:, 1] < y0 + L + 0.03)
              & (xyz[:, 2] < old_top + 0.08))
    lab[in_old] = 250

    # fit check for the new sofa, with the old one taken out of both the boxes and the cloud
    summ = dict(summary, objects=[o for o in summary["objects"] if o is not old])
    keep = lab != 250
    fit = fit_verdict(summ, xyz[keep], L, W, H)
    at_wall = {k: next(r for r in fit[k]["walls"] if r["wall_id"] == left["id"])
               for k in ("by_furniture_boxes", "by_point_cloud")}
    here = "fits" if all(r["fits"] for r in at_wall.values()) else (
        "does_not_fit" if not any(r["fits"] for r in at_wall.values()) else "please_check")

    # clearances from the point cloud: nearest thing standing on the floor, and the free floor in front
    obs = occupancy_obstacles(xyz[keep], walls, H)
    near = min(((foot.distance(g), why, g) for why, g in obs), default=(None, None, None), key=lambda t: t[0] or 0)
    near_seg = [list(p.coords[0]) for p in nearest_points(foot, near[2])] if near[2] is not None else None
    occ = xyz[keep & (lab == 0) & (xyz[:, 2] > 0.08) & (xyz[:, 2] < 1.2)]
    band = occ[(occ[:, 1] > y0) & (occ[:, 1] < y0 + L) & (occ[:, 0] > back + W)]
    x_right = max(w["a"][0] for w in walls)
    front_free = float((np.percentile(band[:, 0], 1) if len(band) > 50 else x_right) - (back + W))
    side_pts = occ[(occ[:, 0] < back + W) & (occ[:, 1] < y0)]
    side_free = float(y0 - np.percentile(side_pts[:, 1], 99)) if len(side_pts) > 50 else None

    out = {
        "source": "ETH3D office (16 photos) -> MapAnything-Apache + simulated AR poses -> SpatialLM layout",
        "units": "metres, z up, floor at z = 0",
        "ceiling_m": summary["ceiling_height_m"],
        "walls": [{"a": w["a"], "b": w["b"], "h": w["height_m"],
                   "inward": [round(float(v), 4) for v in _interior_normal(w, floor)]} for w in walls],
        "floor_polygon": [list(map(float, c)) for c in floor.exterior.coords][:-1],
        "openings": summary["openings"],
        "objects": [o for o in summary["objects"] if o is not old],
        "old_sofa": {"front_x": old_front, "end_y": old_end, "top_z": old_top},
        "product": dict(PRODUCT, place=place),
        "fit": {"verdict_this_wall": here, "verdict_any_wall": fit["verdict"], "wall_id": left["id"],
                "free_run_m": {k.replace("by_", ""): r["longest_free_run_m"] for k, r in at_wall.items()},
                "needed_m": round(L + 2 * 0.05, 3), "clearance_each_end_m": 0.05},
        "clearance_m": {"nearest": None if near[0] is None else round(near[0], 3), "nearest_segment": near_seg,
                        "side_free": None if side_free is None else round(side_free, 3),
                        "front_free": round(front_free, 3)},
    }
    print(json.dumps({k: out[k] for k in ("old_sofa", "product", "fit", "clearance_m")}, indent=1))

    for size, path in ((0.02, ROOT / "viewer/data/scene.json"), (0.01, scratch / "scene_dense.json")):
        p, c, l = voxel(xyz, rgb, lab, size)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(out, points=pack(p, c, l))))
        print(f"{path.name}: {len(p)} points, {path.stat().st_size / 1e6:.1f} MB")

    # photos + cameras for compositing (model output resolution 518x336 = Lanczos resize to width 518, centre crop)
    cams = json.loads((RUN / "recon/cameras.json").read_text())
    out_c = {}
    for n in COMPOSITE_PHOTOS:
        im = Image.open(PHOTOS / f"{n}.png").convert("RGB")
        W0, H0 = im.size
        c = cams[f"{n}.png"]
        s = c["width"] / W0
        off_y = (H0 * s - c["height"]) / 2
        Wt = 2048; f = Wt / W0
        Ht = round(H0 * f)
        K = np.array(c["K"], float)
        Kt = [[K[0, 0] / s * f, 0, K[0, 2] / s * f], [0, K[1, 1] / s * f, (K[1, 2] + off_y) / s * f], [0, 0, 1]]
        im.resize((Wt, Ht), Image.LANCZOS).save(scratch / f"{n}.jpg", quality=94)
        out_c[n] = {"K": Kt, "width": Wt, "height": Ht, "cam2world_opencv": (T @ np.array(c["cam2world"])).tolist()}
    (scratch / "cams.json").write_text(json.dumps(out_c, indent=1))
    print("cams:", list(out_c))


if __name__ == "__main__":
    main()
