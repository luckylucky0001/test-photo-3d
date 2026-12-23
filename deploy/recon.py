"""Photos -> 3D point cloud + cameras, on a Mac (Apple Silicon / MPS), fully offline once weights are cached.

    envs/mapa/bin/python deploy/recon.py --images path/to/photos --out out/room --model mapanything_apache

    # with camera intrinsics + metric poses from the phone's AR session (ARKit / ARCore): much better scale
    envs/mapa/bin/python deploy/recon.py --images path/to/photos --cameras ar_cameras.json --out out/room

--cameras: JSON keyed by photo file name, the same format as the cameras.json this script writes:
    {"IMG_0001.jpg": {"K": 3x3 in pixels of that photo, "cam2world": 4x4 in metres, OpenCV axes}, ...}
    OpenCV axes = x right, y down, z forward. ARKit's camera.transform uses x right, y up, z backward:
    multiply it on the right by diag(1, -1, -1, 1) first. MapAnything models also take K and the poses as
    inputs; for every model the result is then rescaled (similarity transform of the camera centres) so the
    predicted camera positions match the AR ones -> points.ply is in the AR world frame, in metres.
    Why: with photos only, no model measured unseen rooms better than 11-16 %; see docs/ARTICLE.md 4.1.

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
from mapanything.utils.image import load_images, preprocess_inputs  # noqa: E402
from PIL import Image  # noqa: E402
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


def umeyama(src, dst):
    """Similarity (s, R, t) minimising sum ||dst - (s R src + t)||^2 over matched 3D points (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((xs ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s


def load_ar_cameras(path, image_paths):
    cams = json.loads(Path(path).read_text())
    out = []
    for p in image_paths:
        c = cams.get(Path(p).name)
        if c is None:
            raise SystemExit(f"--cameras has no entry for {Path(p).name}")
        out.append((np.asarray(c["K"], np.float64), np.asarray(c["cam2world"], np.float64)))
    return out


def photo_groups(n, size):
    """Capture order -> [(start, stop, first new photo)], as they are reconstructed while the user is still shooting. A short
    last group is filled up with photos that were already reconstructed: a photo on its own has nothing to be compared with."""
    out = [(i, i + size, i) for i in range(0, n - size + 1, size)]
    if n % size:
        out.append((max(n - size, 0), n, n - n % size))
    return out


def align_to_ar(out, ar, metric=False):
    """Rescale / move the reconstruction so its camera centres match the AR camera centres (metres).
    metric: the model already knows the scale from the AR poses. Photos taken from nearly one spot (spread below 30 cm) give a
    scale made of centimetre noise, so there only a small correction is believed."""
    src = np.stack([v["c2w"][:3, 3] for v in out])
    dst = np.stack([c2w[:3, 3] for _, c2w in ar])
    spread = min(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()) for x in (src, dst))
    if spread < 0.02:  # one photo, or all from one spot: orientation of the first photo, scale as it is
        s, R = 1.0, ar[0][1][:3, :3] @ out[0]["c2w"][:3, :3].T
    else:
        s, R, _ = umeyama(src, dst)
        s = float(np.clip(s, 0.9, 1.12)) if metric and spread < 0.3 else s
    t = dst.mean(0) - s * R @ src.mean(0)
    rms = float(np.sqrt(((dst - (s * src @ R.T + t)) ** 2).sum(1).mean()))
    for v in out:
        v["pts"] = v["pts"] @ (s * R).T + t
        c2w = np.eye(4)
        c2w[:3, :3] = R @ v["c2w"][:3, :3]
        c2w[:3, 3] = s * R @ v["c2w"][:3, 3] + t
        v["c2w"] = c2w
    return {"scale_applied": round(float(s), 4), "camera_centre_rms_m": round(rms, 4)}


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


NATIVE_F = 0.53  # focal length / image width that MapAnything-Apache falls back to (about 87 deg), measured


def pad_to_native(img, K):
    """Gray border that widens a photo to the field of view the Apache checkpoint is at home with.

    Given a 67 deg phone photo it predicts about 87 deg rays even when the true intrinsics are supplied, and depth that is
    about 23 % too short (rendered photos; on photos of ScanNet++, which it was trained on, 6 %). With the border the predicted
    focal length is right to 2-3 % on rendered photos and the photos agree with each other."""
    h, w = img.shape[:2]
    f = K[0, 0] / w / NATIVE_F
    if f < 1.05:
        return img, K, (1.0, 1.0)
    W = int(round(w * f))
    H = int(round(h * f)) if w >= h else max(int(round(0.75 * W)), h)  # upright photos go into a landscape frame too
    x, y = (W - w) // 2, (H - h) // 2
    out = np.full((H, W, 3), 127, np.uint8)
    out[y:y + h, x:x + w] = img
    K = K.copy()
    K[0, 2] += x
    K[1, 2] += y
    return out, K, (H / h, W / w)


@torch.no_grad()
def reconstruct(model, norm_type, image_paths, name, device, precision="fp32", mem_efficient=False, ar=None, pad=True, use_poses=True):
    """ar: [(K, cam2world)] per photo; use_poses=False uses only the intrinsics (they are in every photo's EXIF data)."""
    use_ar_inputs = ar is not None and name.startswith("mapanything")
    crop = None
    if use_ar_inputs:
        raw, f, sizes = [], (1.0, 1.0), []
        for p, (K, c2w) in zip(image_paths, ar):
            img = np.array(Image.open(p).convert("RGB"))
            h0, w0 = img.shape[:2]
            if pad and name == "mapanything_apache":
                img, K, f = pad_to_native(img, K)
            sizes.append((h0 / w0, *f))
            raw.append({"img": torch.from_numpy(img), "intrinsics": torch.from_numpy(K.astype(np.float32)),
                        **({"camera_poses": torch.from_numpy(c2w.astype(np.float32)), "is_metric_scale": torch.tensor([True])} if use_poses else {})})
        if (np.max(sizes, 0) / np.min(sizes, 0)).max() > 1.05:  # autofocus changes the focal length a little, that is fine
            raise ValueError("the photos of one reconstruction must have the same size, orientation and lens; split them into groups")
        views = preprocess_inputs(raw, norm_type=norm_type)
        if max(f) > 1:  # the photo inside the grey border, in model pixels
            H, W = views[0]["img"].shape[-2:]
            y, x = (int(np.ceil(n * (1 - 1 / k) / 2)) + 1 for n, k in zip((H, W), f))
            crop = (slice(y, H - y), slice(x, W - x))
    else:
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
            **(dict(ignore_calibration_inputs=False, ignore_pose_inputs=not use_poses, ignore_depth_inputs=True,
                    ignore_depth_scale_inputs=True, ignore_pose_scale_inputs=not use_poses) if use_ar_inputs else {}),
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
        kpx = v["intrinsics"][0].float().cpu().numpy().astype(np.float64) if use_ar_inputs else K.astype(np.float64)
        if crop is not None:
            pts, conf, mask, img = pts[crop], conf[crop], mask[crop], img[crop]
            K, kpx = K.copy(), kpx.copy()
            for k in (K, kpx):
                k[0, 2] -= crop[1].start
                k[1, 2] -= crop[0].start
        out.append(dict(pts=pts, conf=conf, mask=mask, rgb=img, c2w=c2w, K=K, K_true=kpx))
    align = align_to_ar(out, ar, metric=use_ar_inputs) if ar is not None and use_poses else None
    return out, infer_s, align


def save_views(path, paths, views, conf_percentile):
    """Per-photo point maps for the floor-plan step (deploy/floorplan.py, deploy/openings.py): which pixel saw what."""
    keep = []
    for v in views:
        k = v["mask"] & np.isfinite(v["pts"]).all(-1)
        if conf_percentile > 0 and k.any():
            k &= v["conf"] >= np.percentile(v["conf"][k], conf_percentile)
        keep.append(k)
    np.savez(path, names=np.array([Path(p).name for p in paths]), pts=np.stack([v["pts"] for v in views]).astype(np.float32),
             rgb=np.stack([v["rgb"] for v in views]), keep=np.stack(keep), K=np.stack([v["K"] for v in views]),
             K_true=np.stack([v["K_true"] for v in views]),
             cam2world=np.stack([v["c2w"] for v in views]))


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
    ap.add_argument("--pad", action=argparse.BooleanOptionalAction, default=True,
                    help="with --cameras: grey border around narrow photos for mapanything_apache (see pad_to_native)")
    ap.add_argument("--save-views", action="store_true",
                    help="also write views.npz (per-photo point maps), which the floor-plan step uses")
    ap.add_argument("--cameras", help="AR camera intrinsics + metric poses per photo (JSON, see top of file)")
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

    ar = load_ar_cameras(args.cameras, paths) if args.cameras else None
    if ar is not None and len(ar) < 3:
        raise SystemExit("--cameras needs at least 3 photos to fix the scale from the camera positions")
    t0 = time.time()
    model, norm_type = load_model(args.model, device)
    load_s = time.time() - t0
    runs = []
    for _ in range(max(1, args.repeat)):
        views, infer_s, align = reconstruct(model, norm_type, paths, args.model, device, args.precision,
                                            args.mem_efficient, ar, args.pad)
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
    if args.save_views:
        save_views(out / "views.npz", paths, views, args.conf_percentile)
    (out / "cameras.json").write_text(json.dumps(cams, indent=1))
    _, _, _, is_metric, lic = MODELS[args.model]
    meta = {
        "model": args.model,
        "weights_license": lic,
        "metric_scale": is_metric or ar is not None,
        "scale_source": "ar_cameras" if ar is not None else ("model" if is_metric else None),
        "ar_alignment": align,
        "units": "metres" if is_metric or ar is not None else "arbitrary (not metric!)",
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
    if not is_metric and ar is None:
        print("WARNING: this model's output has no real-world scale; use mapanything_apache or da3_nested for "
              "measurements, or rescale with a known length.", file=sys.stderr)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    main()
