"""Point cloud -> structured room layout (walls / doors / windows / furniture boxes) + a "does it fit" check.

    envs/spatiallm/bin/python deploy/layout.py --points out/room/points.ply --cameras out/room/cameras.json \
        --out out/room/layout --fit 2.1x0.9x0.85

Steps
  1. gravity + Manhattan alignment (SpatialLM expects z-up, walls roughly along x/y, metric scale):
       up    = average camera "up" (from cameras.json), refined with floor/ceiling normals
       yaw   = dominant wall-normal direction (mod 90 deg)
  2. SpatialLM1.1-Qwen-0.5B on MPS / CPU (see bench/spatiallm_mps.py for the Mac port)
  3. summary.json: wall lengths, room extent / height, doors, windows, objects (category + L x W x H)
  4. --fit LxWxH (metres): deploy/fitcheck.py works on the 2-D floor plan. For every wall it looks for a
     free run >= L (+ clearance) in a strip W deep along the wall, keeping clear of the floor in front of doors,
     low windows, other walls and whatever stands on the floor below H; and checks H against the wall height.
     It asks twice, once with SpatialLM's furniture boxes as obstacles and once with the occupied floor of the
     point cloud, and answers "fits" / "does_not_fit" only when both agree, else "please_check".
     A first-pass filter, not a CAD check.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

from bench.spatiallm_mps import load_model, predict_layout  # noqa: E402  (applies spconv/flash shims)
from deploy.fitcheck import fit_verdict  # noqa: E402


def _rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def align_point_cloud(pcd, cameras=None, up_hint=None):
    """Return (aligned_pcd, 4x4 transform) so that z is up, walls ~ x/y axes, floor at z ~ 0."""
    pts = np.asarray(pcd.points)
    if up_hint is not None:
        up = np.asarray(up_hint, dtype=float)
    elif cameras:
        # OpenCV camera y axis points down -> up = -mean(y axis of cam2world)
        ys = np.array([np.asarray(c["cam2world"])[:3, 1] for c in cameras.values()])
        up = -ys.mean(0)
    else:
        up = np.array([0.0, -1.0, 0.0])  # assume first camera roughly upright
    up /= np.linalg.norm(up)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    n = np.asarray(pcd.normals)
    for _ in range(2):  # refine up with horizontal surfaces (floor / ceiling / tables)
        h = np.abs(n @ up) > 0.9
        if h.sum() > 100:
            nn = n[h] * np.sign(n[h] @ up)[:, None]
            up = nn.mean(0)
            up /= np.linalg.norm(up)
    R1 = _rot_a_to_b(up, np.array([0.0, 0.0, 1.0]))
    n1 = n @ R1.T
    walls = np.abs(n1[:, 2]) < 0.2
    yaw = 0.0
    if walls.sum() > 100:
        th = np.arctan2(n1[walls, 1], n1[walls, 0])
        yaw = np.angle(np.mean(np.exp(4j * th))) / 4  # dominant direction mod 90 deg
    cz, sz = np.cos(-yaw), np.sin(-yaw)
    R2 = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R = R2 @ R1
    p = pts @ R.T
    t = -np.array([0, 0, np.percentile(p[:, 2], 1)])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(p + t)
    out.colors = pcd.colors
    return out, T


def _peak_mem_gb(model):
    import resource

    import torch

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    if model.device.type == "mps":
        return max(rss, torch.mps.driver_allocated_memory() / 1e9)
    return rss


def summarize(layout):
    walls = []
    for w in layout.walls:
        length = float(np.hypot(w.bx - w.ax, w.by - w.ay))
        walls.append({"id": w.id, "a": [w.ax, w.ay], "b": [w.bx, w.by], "length_m": round(length, 3),
                      "height_m": round(float(w.height), 3)})
    xs = [c for w in layout.walls for c in (w.ax, w.bx)]
    ys = [c for w in layout.walls for c in (w.ay, w.by)]
    openings = []
    for kind, items in (("door", layout.doors), ("window", layout.windows)):
        for d in items:
            openings.append({"type": kind, "wall_id": d.wall_id, "center": [d.position_x, d.position_y, d.position_z],
                             "width_m": round(float(d.width), 3), "height_m": round(float(d.height), 3)})
    objects = []
    for b in layout.bboxes:
        objects.append({"class": b.class_name, "center": [b.position_x, b.position_y, b.position_z],
                        "size_m": [round(float(s), 3) for s in (b.scale_x, b.scale_y, b.scale_z)],
                        "yaw_rad": float(b.angle_z)})
    return {
        "room_extent_m": [round(max(xs) - min(xs), 3), round(max(ys) - min(ys), 3)] if xs else None,
        "ceiling_height_m": round(max(w["height_m"] for w in walls), 3) if walls else None,
        "walls": walls,
        "openings": openings,
        "objects": objects,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", required=True)
    ap.add_argument("--cameras", help="cameras.json from deploy/recon.py (better up-vector)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-align", action="store_true", help="point cloud is already z-up + Manhattan aligned")
    ap.add_argument("--up", choices=["cameras", "z"], default="cameras",
                    help="initial up-vector: from cameras.json (photos) or +z (e.g. scanner meshes)")
    ap.add_argument("--model", default="manycore-research/SpatialLM1.1-Qwen-0.5B")
    ap.add_argument("--fit", help="furniture size LxWxH in metres, e.g. 2.1x0.9x0.85")
    ap.add_argument("--safety-band", type=float, default=0.0,
                    help="answer please_check when the deciding wall's margin is within this fraction of its length "
                         "(e.g. 0.05) to absorb scale error; off by default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decode", choices=["sample", "greedy"], default="greedy",
                    help="SpatialLM decoding: deterministic greedy (same photos -> same answer) or the official "
                         "sampling (temperature 0.6, varies run to run)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = torch default)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pcd = o3d.io.read_point_cloud(args.points)
    T = np.eye(4)
    if not args.no_align:
        cams = json.loads(Path(args.cameras).read_text()) if args.cameras else None
        pcd, T = align_point_cloud(pcd, cams, up_hint=[0, 0, 1] if args.up == "z" else None)
    aligned = out / "points_aligned.ply"
    o3d.io.write_point_cloud(str(aligned), pcd)
    np.savetxt(out / "align_transform.txt", T)

    import torch

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = None if args.device == "auto" else args.device
    t0 = time.time()
    tok, model = load_model(args.model, "float32" if device == "cpu" else "bfloat16", device)
    t1 = time.time()
    layout, n_tok, n_pts = predict_layout(model, tok, str(aligned), seed=args.seed, greedy=args.decode == "greedy",
                                          guard=True)
    decode = args.decode
    if layout.guard_tripped or n_tok >= 4096:
        # repetition loop (mostly greedy, 7 of 107 test scenes): redo with fixed-seed sampling, still repeatable
        layout, n_tok2, _ = predict_layout(model, tok, str(aligned), seed=args.seed, greedy=False, guard=True)
        n_tok += n_tok2
        decode = f"{args.decode} -> sample(seed {args.seed}) after a repetition loop"
    t2 = time.time()
    (out / "layout.txt").write_text(layout.to_language_string())
    summary = summarize(layout)
    summary["timing"] = {"device": str(model.device), "decode": decode, "model_load_s": round(t1 - t0, 1),
                         "layout_s": round(t2 - t1, 1), "torch_threads": torch.get_num_threads(), "new_tokens": n_tok, "input_points": n_pts,
                         "tokens_per_s": round(n_tok / max(t2 - t1, 1e-6), 1), "peak_mem_gb": round(_peak_mem_gb(model), 2)}
    if args.fit:
        L, W, H = (float(x) for x in args.fit.lower().split("x"))
        fv = fit_verdict(summary, np.asarray(pcd.points), L, W, H, band=args.safety_band)
        summary["fit_verdict"] = fv["verdict"]
        summary["fit_margin_rel_to_wall"] = fv["margin_rel_to_wall"]  # spare (+) or missing (-) length / wall length
        summary["fit_close_call"] = fv["close_call"]
        summary["fit_check"] = fv["by_furniture_boxes"]
        summary["fit_check_point_cloud"] = fv["by_point_cloud"]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k in ("room_extent_m", "ceiling_height_m", "fit_verdict", "fit_margin_rel_to_wall", "fit_check", "timing")},
                     indent=1))
    print(f"{len(summary['walls'])} walls, {len(summary['openings'])} openings, {len(summary['objects'])} objects "
          f"-> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
