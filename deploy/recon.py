"""Photos -> 3D point cloud + cameras, on a Mac (Apple Silicon / MPS), fully offline once weights are cached.

    envs/mapa/bin/python deploy/recon.py --images path/to/photos --out out/room --model mapanything_apache

Outputs (in --out):
    points.ply      coloured point cloud (metres for metric models), confidence-filtered, voxel-downsampled
    cameras.json    per image: K (3x3), cam2world (4x4, OpenCV: x right, y down, z forward), width, height
    meta.json       model, weights licence, metric or not, precision, timings, point count
Models: see MODELS in bench/dense_n_view_mps.py (mapanything_apache, mapanything, da3_nested, vggt, da3_giant,
        da3_large, pi3, worldmirror, anysplat). Only mapanything* and da3_nested output real-world scale.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.dense_n_view_mps import MAPA, MODELS, build_model  # noqa: E402  (also applies the Mac shims)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from mapanything.utils.geometry import quaternion_to_rotation_matrix  # noqa: E402
from mapanything.utils.image import load_images  # noqa: E402
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".heic", ".webp")


def model_cfg(name):
    hydra_model, extra, *_ = MODELS[name]
    with initialize_config_dir(config_dir=str(MAPA / "configs"), version_base=None):
        cfg = compose(
            config_name="dense_n_view_benchmark",
            overrides=[f"model={hydra_model}", "hydra.run.dir=.", "machine.root_data_dir=/tmp"] + extra,
            return_hydra_config=True,
        )
    return cfg


def load_model(name, device):
    cfg = model_cfg(name)
    return build_model(name, cfg, device), cfg.model.data_norm_type


def intrinsics_from_rays(ray_dirs):
    """Least-squares pinhole K from unit ray directions (H,W,3) in the camera frame."""
    H, W, _ = ray_dirs.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = ray_dirs[..., 0] / ray_dirs[..., 2]
    y = ray_dirs[..., 1] / ray_dirs[..., 2]
    fx, cx = np.polyfit(x.ravel(), u.ravel(), 1)
    fy, cy = np.polyfit(y.ravel(), v.ravel(), 1)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def write_ply(path, xyz, rgb):
    xyz = xyz.astype(np.float32)
    rgb = rgb.astype(np.uint8)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["r"], rec["g"], rec["b"] = rgb.T
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(rec.tobytes())


def peak_mem_gb(device):
    """Peak process RSS (CPU) or MPS driver allocation (GPU; unified memory) in GB."""
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
    if device.type == "mps":
        return max(rss, torch.mps.driver_allocated_memory() / 1e9)
    return rss


def voxel_downsample(xyz, rgb, voxel):
    if voxel <= 0:
        return xyz, rgb
    keys = np.floor(xyz / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return xyz[idx], rgb[idx]


@torch.no_grad()
def reconstruct(model, norm_type, image_paths, name, device, precision="fp32", mem_efficient=False):
    views = load_images(image_paths, norm_type=norm_type)
    for v in views:
        for k, val in v.items():
            if torch.is_tensor(val):
                v[k] = val.to(device)
    t = time.time()
    if name.startswith("mapanything"):
        preds = model.infer(
            views, memory_efficient_inference=mem_efficient, use_amp=precision != "fp32", amp_dtype="bf16",
            apply_mask=True, mask_edges=True, apply_confidence_mask=False,
        )
    else:
        ctx = torch.autocast("mps", dtype=torch.bfloat16) if precision == "bf16" and device.type == "mps" else torch.no_grad()
        with ctx:
            preds = model(views)
    if device.type == "mps":
        torch.mps.synchronize()
    infer_s = time.time() - t

    norm = IMAGE_NORMALIZATION_DICT[norm_type]
    mean = torch.as_tensor(norm.mean, device=device).view(1, 3, 1, 1)
    std = torch.as_tensor(norm.std, device=device).view(1, 3, 1, 1)
    out = []
    for v, p in zip(views, preds):
        pts = p["pts3d"][0].float().cpu().numpy()
        conf = p["conf"][0].float().cpu().numpy() if "conf" in p else np.ones(pts.shape[:2], np.float32)
        mask = p["mask"][0, ..., 0].cpu().numpy().astype(bool) if "mask" in p else np.ones(pts.shape[:2], bool)
        img = ((v["img"] * std + mean).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)
        R = quaternion_to_rotation_matrix(p["cam_quats"].float())[0].cpu().numpy()
        c2w = np.eye(4)
        c2w[:3, :3] = R
        c2w[:3, 3] = p["cam_trans"][0].float().cpu().numpy()
        if "intrinsics" in p:
            K = p["intrinsics"][0].float().cpu().numpy()
        else:
            K = intrinsics_from_rays(p["ray_directions"][0].float().cpu().numpy())
        out.append(dict(pts=pts, conf=conf, mask=mask, rgb=img, c2w=c2w, K=K))
    return out, infer_s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of photos (same size) or a single image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mapanything_apache", choices=list(MODELS))
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"],
                    help="auto = bf16 on the Mac GPU (MapAnything 2.7x faster, same accuracy: results/tables.md "
                         "section 2), fp32 on CPU")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"],
                    help="auto = Apple GPU (mps) if available, else cpu")
    ap.add_argument("--max-views", type=int, default=32, help="evenly subsample if more photos are given")
    ap.add_argument("--conf-percentile", type=float, default=20, help="drop this %% lowest-confidence pixels per view")
    ap.add_argument("--voxel", type=float, default=0.01, help="voxel size for downsampling (model units)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = torch default)")
    ap.add_argument("--mem-efficient", action=argparse.BooleanOptionalAction, default=True,
                    help="MapAnything chunked inference (default on): on M6 CPU it halves peak memory (20.6 -> 10.4 GB) "
                         "and is faster (17.2 -> 14.1 s for 8 views); on MPS speed is unchanged")
    ap.add_argument("--repeat", type=int, default=1, help="run inference N times (timing: first run includes warm-up)")
    args = ap.parse_args()

    p = Path(args.images)
    paths = sorted(str(f) for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [str(p)]
    if len(paths) > args.max_views:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, args.max_views).round().astype(int)]
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if args.precision == "auto":
        args.precision = "bf16" if device.type == "mps" else "fp32"

    t0 = time.time()
    model, norm_type = load_model(args.model, device)
    load_s = time.time() - t0
    runs = []
    for _ in range(max(1, args.repeat)):
        views, infer_s = reconstruct(model, norm_type, paths, args.model, device, args.precision, args.mem_efficient)
        runs.append(round(infer_s, 2))

    xyz, rgb, cams = [], [], {}
    for path, v in zip(paths, views):
        keep = v["mask"] & np.isfinite(v["pts"]).all(-1)
        if args.conf_percentile > 0:
            keep &= v["conf"] >= np.percentile(v["conf"][keep], args.conf_percentile)
        xyz.append(v["pts"][keep])
        rgb.append(v["rgb"][keep])
        H, W = v["conf"].shape
        cams[Path(path).name] = {"K": v["K"].tolist(), "cam2world": v["c2w"].tolist(), "width": W, "height": H}
    xyz, rgb = voxel_downsample(np.concatenate(xyz), np.concatenate(rgb), args.voxel)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_ply(out / "points.ply", xyz, rgb)
    (out / "cameras.json").write_text(json.dumps(cams, indent=1))
    _, _, _, is_metric, lic = MODELS[args.model]
    meta = {
        "model": args.model,
        "weights_license": lic,
        "metric_scale": is_metric,
        "units": "metres" if is_metric else "arbitrary (not metric!)",
        "precision": args.precision,
        "device": str(device),
        "num_images": len(paths),
        "model_load_s": round(load_s, 2),
        "inference_s": round(infer_s, 2),
        "inference_s_all_runs": runs,
        "torch_threads": torch.get_num_threads(),
        "mem_efficient": args.mem_efficient,
        "peak_mem_gb": round(peak_mem_gb(device), 2),
        "num_points": int(len(xyz)),
        "bbox_extent": (xyz.max(0) - xyz.min(0)).round(3).tolist() if len(xyz) else None,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    if not is_metric:
        print("WARNING: this model's output has no real-world scale; use mapanything_apache or da3_nested for "
              "measurements, or rescale with a known length.", file=sys.stderr)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    main()
