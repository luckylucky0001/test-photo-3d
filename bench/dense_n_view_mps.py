"""Dense up-to-N-view metric reconstruction benchmark, ported to Apple Silicon (MPS).

This is a faithful re-implementation of
third_party/map-anything/benchmarking/dense_n_view/benchmark.py (Apache-2.0, Meta) with:
  * device = mps (the original hard-codes cuda/cpu), fp32 inference (no CUDA autocast on Mac)
  * the same datasets / view sampling / metric code (imported from the original file)
  * extra, furniture-fit oriented metrics:
      - metric_dist_rel_err: median relative error of point-to-point distances (pairs > 0.5 m apart)
        using the model's *own* metric scale, with no scale alignment at all  -> "if I measure a
        2 m span, how far off am I?"  (only meaningful for metric models)
      - shape_dist_rel_err: same, but after the benchmark's scale normalisation (shape only)
      - cam_scaled_dist_rel_err: same, but the scale comes only from the camera positions (rescale so the
        spread of predicted camera centres matches the true one) -> what a phone app gets by scaling any
        model's output to ARKit / ARCore camera positions (true positions here, so an upper bound)
  * latency per multi-view set and peak MPS memory
  * extra models via adapters (WorldMirror, AnySplat), see bench/adapters/

Run:  envs/mapa/bin/python bench/dense_n_view_mps.py --model vggt --num-views 8
"""

import argparse
import math
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPA = ROOT / "third_party" / "map-anything"
sys.path.insert(0, str(MAPA))
sys.path.insert(0, str(ROOT))

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

# The external-model wrappers in map-anything query the CUDA compute capability to pick bf16/fp16.
# On a Mac there is no CUDA; returning (0, 0) makes them pick fp16 for a `torch.autocast("cuda")`
# context that is a no-op without CUDA -> inference runs in fp32 on MPS.
if not torch.cuda.is_available():
    torch.cuda.get_device_capability = lambda *a, **k: (0, 0)

from hydra import compose, initialize_config_dir  # noqa: E402

from benchmarking.dense_n_view.benchmark import get_all_info_for_metric_computation  # noqa: E402
from mapanything.datasets import get_test_data_loader  # noqa: E402
from mapanything.models import init_model  # noqa: E402
from mapanything.utils.metrics import (  # noqa: E402
    calculate_auc_np,
    evaluate_ate,
    l2_distance_of_unit_ray_directions_to_angular_error,
    m_rel_ae,
    se3_to_relative_pose_error,
    thresh_inliers,
)

# name -> (hydra model config, hydra overrides, how to build, is_metric, license of weights)
MODELS = {
    "mapanything": ("mapanything", [], "hf:facebook/map-anything", True, "CC-BY-NC-4.0"),
    "mapanything_apache": ("mapanything", [], "hf:facebook/map-anything-apache", True, "Apache-2.0"),
    "vggt": ("vggt", [], "hydra", False, "CC-BY-NC-4.0 (VGGT-1B)"),
    "da3_giant": ("da3", [], "hydra", False, "CC-BY-NC-4.0"),
    "da3_large": (
        "da3",
        ["model.model_config.hf_model_name=depth-anything/DA3-LARGE-1.1"],
        "hydra",
        False,
        # The HF model card says Apache-2.0, the official GitHub README table says CC BY-NC 4.0 (checked 2026-12-17).
        "CC-BY-NC-4.0 (disputed: HF card says Apache-2.0)",
    ),
    "da3_nested": ("da3_nested", [], "hydra", True, "CC-BY-NC-4.0"),
    "pi3": ("pi3", [], "hydra", False, "BSD-2-Clause"),
    "worldmirror": ("vggt", [], "adapter:worldmirror", False, "Tencent Hunyuan Community License"),
    "anysplat": ("vggt", [], "adapter:anysplat", False, "MIT"),
}

DATA_ROOT = ROOT / "data" / "mapa_bench"
META_DIR = ROOT / "data" / "mapa_bench_metadata"


def write_scene_lists():
    """We only downloaded a subset of ScanNet++ -> build the split files from what is on disk."""
    (META_DIR / "test").mkdir(parents=True, exist_ok=True)
    counts = {}
    for ds, fname in [("eth3d", "eth3d"), ("scannetppv2", "scannetppv2")]:
        d = DATA_ROOT / ds
        scenes = sorted(p.name for p in d.iterdir() if (p / "scene_meta.json").exists()) if d.exists() else []
        np.save(META_DIR / "test" / f"{fname}_scene_list_test.npy", np.array(scenes, dtype=object))
        counts[ds] = len(scenes)
    return counts


def build_model(name, cfg, device, mapa_inputs="images"):
    _, _, how, _, _ = MODELS[name]
    if how.startswith("hf:"):
        from mapanything.models import MapAnything

        model = MapAnything.from_pretrained(how[3:])
        # The HF config enables every geometric input (probabilities 1), and the benchmark dataset attaches GT
        # ray_directions_cam / depth_along_ray to each view -> without this, MapAnything would silently be fed GT
        # intrinsics and depth.  "images" = images only (the protocol every other model gets);
        # "calib" = images + GT intrinsics (what a phone's EXIF focal length could provide);
        # "posed" = images + GT intrinsics + GT metric camera poses (upper bound for ARKit / ARCore tracking).
        model._configure_geometric_input_config(use_calibration=mapa_inputs in ("calib", "posed"), use_depth=False,
                                                use_pose=mapa_inputs == "posed", use_depth_scale=False,
                                                use_pose_scale=mapa_inputs == "posed")
        print(f"[{name}] geometric inputs: {mapa_inputs}", {k: model.geometric_input_config[k] for k in
              ("overall_prob", "ray_dirs_prob", "depth_prob", "cam_prob")}, flush=True)
    elif how == "hydra":
        model = init_model(cfg.model.model_str, cfg.model.model_config, torch_hub_force_reload=False)
    elif how == "adapter:worldmirror":
        from bench.adapters.worldmirror import WorldMirrorWrapper

        model = WorldMirrorWrapper()
    elif how == "adapter:anysplat":
        from bench.adapters.anysplat import AnySplatWrapper

        model = AnySplatWrapper()
    else:
        raise ValueError(how)
    return model.to(device).eval()


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def pairwise_dist_rel_err(gt, pr, mask, rng, n_pairs=20000, min_dist=0.5):
    """Median |d_pr - d_gt| / d_gt over random valid point pairs with d_gt > min_dist.
    gt/pr: list over views of (H,W,3) numpy arrays in the same frame; mask: list of (H,W) bool."""
    g = np.concatenate([x[m] for x, m in zip(gt, mask)], 0)
    p = np.concatenate([x[m] for x, m in zip(pr, mask)], 0)
    if len(g) < 100:
        return float("nan")
    i = rng.integers(0, len(g), n_pairs)
    j = rng.integers(0, len(g), n_pairs)
    dg = np.linalg.norm(g[i] - g[j], axis=-1)
    dp = np.linalg.norm(p[i] - p[j], axis=-1)
    keep = dg > min_dist
    if keep.sum() < 50:
        return float("nan")
    return float(np.median(np.abs(dp[keep] - dg[keep]) / dg[keep]))


def install_fov_crop(deg):
    """Controlled field-of-view experiment: center-crop every ScanNet++ view at its *source* resolution
    (image, rendered depth, intrinsics) to a horizontal FOV of `deg` before the benchmark's usual resize
    to 518x336. Same scenes, same sampled frames, same model input size -> only the FOV changes.
    Patched in-process, so it needs --workers 0 (spawned loader workers would re-import the original)."""
    import mapanything.datasets.wai.scannetpp as snpp

    orig = snpp.load_frame
    shown = []

    def load_frame_cropped(scene_root, name, *a, **kw):
        v = orig(scene_root, name, *a, **kw)
        K = v["intrinsics"].clone()
        H, W = v["image"].shape[-2:]
        cw = min(W, int(round(2 * float(K[0, 0]) * math.tan(math.radians(deg / 2)))))
        ch = min(H, int(round(cw * H / W)))
        x0 = min(max(int(round(float(K[0, 2]) - cw / 2)), 0), W - cw)
        y0 = min(max(int(round(float(K[1, 2]) - ch / 2)), 0), H - ch)
        v["image"] = v["image"][..., y0:y0 + ch, x0:x0 + cw]
        v["rendered_depth"] = v["rendered_depth"][y0:y0 + ch, x0:x0 + cw]
        K[0, 2] -= x0
        K[1, 2] -= y0
        v["intrinsics"] = K
        if not shown:
            hfov = 2 * math.degrees(math.atan(cw / 2 / float(K[0, 0])))
            print(f"[fov-crop] {W}x{H} -> {cw}x{ch} at ({x0},{y0}), horizontal FOV {hfov:.1f} deg", flush=True)
            shown.append(1)
        return v

    snpp.load_frame = load_frame_cropped


@torch.no_grad()
def run(args):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    counts = write_scene_lists()
    if args.fov_crop:
        install_fov_crop(args.fov_crop)
        args.workers = 0
    hydra_model, extra, _, is_metric, lic = MODELS[args.model]

    with initialize_config_dir(config_dir=str(MAPA / "configs"), version_base=None):
        cfg = compose(
            config_name="dense_n_view_benchmark",
            overrides=[
                f"machine.root_data_dir={DATA_ROOT}",
                f"machine.mapanything_dataset_metadata_dir={META_DIR}",
                f"machine.root_experiments_dir={ROOT / 'outputs'}",
                f"model={hydra_model}",
                "dataset=benchmark_518_eth3d_snpp_tav2",
                f"dataset.num_views={args.num_views}",
                "hydra.run.dir=.",
            ]
            + extra,
            return_hydra_config=True,
        )
    ds_strs = {
        "eth3d": cfg.dataset.eth3d_wai.test.dataset_str,
        "scannetppv2": cfg.dataset.scannetpp_wai.test.dataset_str,
    }

    torch.manual_seed(0)
    np.random.seed(0)
    t0 = time.time()
    model = build_model(args.model, cfg, device, args.mapa_inputs)
    load_s = time.time() - t0
    print(f"[{args.model}] loaded in {load_s:.1f}s on {device}", flush=True)

    sub = "dense_n_view" if args.precision == "fp32" and not args.tag else f"dense_n_view_{args.tag or args.precision}"
    out_dir = ROOT / "results" / sub / args.model / f"{args.num_views}v"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": args.model,
        "num_views": args.num_views,
        "weights_license": lic,
        "is_metric": is_metric,
        "device": str(device),
        "torch": torch.__version__,
        "precision": args.precision,
        "model_load_s": load_s,
        "fov_crop_deg": args.fov_crop or None,
        "mapanything_geometric_inputs": args.mapa_inputs if MODELS[args.model][2].startswith("hf:") else None,
        "datasets": {},
    }
    peak_mem = 0
    rng = np.random.default_rng(0)

    for ds_name in args.datasets.split(","):
        n_scenes = counts[ds_name]
        if n_scenes == 0:
            print("no scenes for", ds_name)
            continue
        n_sets = n_scenes * args.sets_per_scene
        loader = get_test_data_loader(
            f"{n_sets} @ {ds_strs[ds_name]}",
            batch_size=1,
            num_workers=args.workers,
            pin_mem=False,
            shuffle=False,
            drop_last=False,
        )
        loader.dataset.set_epoch(0)
        rows = []
        for k, batch in enumerate(loader):
            if args.max_sets and k >= args.max_sets:
                break
            n_views = len(batch)
            for view in batch:
                view["idx"] = view["idx"][2:]
            skip = {"depthmap", "dataset", "label", "instance", "idx", "true_shape", "rng", "data_norm_type"}
            for view in batch:
                for key in view:
                    if key not in skip:
                        view[key] = view[key].to(device)

            sync(device)
            t = time.time()
            if args.precision == "bf16":
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    preds = model(batch)
                preds = [{k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in p.items()} for p in preds]
            else:
                preds = model(batch)
            sync(device)
            dt = time.time() - t
            if device.type == "mps":
                peak_mem = max(peak_mem, torch.mps.driver_allocated_memory())

            gt_info, pr_info, valid_masks = get_all_info_for_metric_computation(batch, preds)
            b = 0
            scene = batch[0]["label"][b]
            pm_rel, pm_in, z_rel, z_in, ray_err, gtp, prp = [], [], [], [], [], [], []
            for v in range(n_views):
                m = valid_masks[v][b].numpy()
                g, p = gt_info["pts3d"][v][b].numpy(), pr_info["pts3d"][v][b].numpy()
                pm_rel.append(m_rel_ae(gt=g, pred=p, mask=m))
                pm_in.append(thresh_inliers(gt=g, pred=p, mask=m, thresh=1.03))
                gz, pz = gt_info["z_depths"][v][b].numpy(), pr_info["z_depths"][v][b].numpy()
                z_rel.append(m_rel_ae(gt=gz, pred=pz, mask=m))
                z_in.append(thresh_inliers(gt=gz, pred=pz, mask=m, thresh=1.03))
                l2 = torch.norm(gt_info["ray_directions"][v][b] - pr_info["ray_directions"][v][b], dim=-1)
                ray_err.append(torch.mean(l2_distance_of_unit_ray_directions_to_angular_error(l2)).cpu().numpy())
                gtp.append(gt_info["poses"][v][b])
                prp.append(pr_info["poses"][v][b])
            ate = evaluate_ate(gt_traj=gtp, est_traj=prp)
            r_err, t_err = se3_to_relative_pose_error(
                pred_se3=torch.stack(prp), gt_se3=torch.stack(gtp), num_frames=n_views
            )
            auc5, _ = calculate_auc_np(r_err.cpu().numpy(), t_err.cpu().numpy(), max_threshold=5)
            auc30, _ = calculate_auc_np(r_err.cpu().numpy(), t_err.cpu().numpy(), max_threshold=30)

            # --- extra: measurement error in metres-space ---
            gt_ms = gt_info["metric_scale"][b].numpy().reshape(())  # avg-dist norm factor of GT (metres)
            pr_ms = pr_info["metric_scale"][b].numpy().reshape(())
            masks = [valid_masks[v][b].numpy() for v in range(n_views)]
            g_norm = [gt_info["pts3d"][v][b].numpy() for v in range(n_views)]
            p_norm = [pr_info["pts3d"][v][b].numpy() for v in range(n_views)]
            rng_state = rng.bit_generator.state  # replay the same point pairs for cam_scaled_dist_rel_err
            shape_err = pairwise_dist_rel_err(
                [x * gt_ms for x in g_norm], [x * gt_ms for x in p_norm], masks, rng
            )
            # Scale taken from the camera positions alone (what ARKit / ARCore tracking gives a phone app):
            # rescale the prediction so the spread of its camera centres matches the true one. Works for any model.
            gc = np.stack([x[:3, 3].cpu().numpy() for x in gtp])
            pc = np.stack([x[:3, 3].cpu().numpy() for x in prp])
            spread_p = np.sqrt(((pc - pc.mean(0)) ** 2).sum())
            cam_s = np.sqrt(((gc - gc.mean(0)) ** 2).sum()) / spread_p if spread_p > 1e-9 else float("nan")
            rng_c = np.random.default_rng()
            rng_c.bit_generator.state = rng_state
            cam_err = pairwise_dist_rel_err(
                [x * gt_ms for x in g_norm], [x * gt_ms * cam_s for x in p_norm], masks, rng_c
            )
            metric_err = (
                pairwise_dist_rel_err([x * gt_ms for x in g_norm], [x * pr_ms for x in p_norm], masks, rng)
                if is_metric
                else float("nan")
            )
            row = {
                "scene": scene,
                "pointmaps_abs_rel": float(np.mean(pm_rel)),
                "pointmaps_inlier_thres_103": float(np.mean(pm_in)),
                "z_depth_abs_rel": float(np.mean(z_rel)),
                "z_depth_inlier_thres_103": float(np.mean(z_in)),
                "ray_dirs_err_deg": float(np.mean(ray_err)),
                "pose_ate_rmse": float(ate),
                "pose_auc_5": float(auc5 * 100),
                "pose_auc_30": float(auc30 * 100),
                "metric_scale_abs_rel": float(abs(pr_ms - gt_ms) / gt_ms) if is_metric else float("nan"),
                "metric_dist_rel_err": metric_err,
                "cam_scaled_dist_rel_err": cam_err,
                "cam_scale_abs_rel": float(abs(cam_s - 1)),
                "shape_dist_rel_err": shape_err,
                "latency_s": dt,
            }
            rows.append(row)
            if k % 10 == 0:
                print(
                    f"  {ds_name} {k + 1}/{n_sets} {scene} auc5={row['pose_auc_5']:.1f} "
                    f"rel={row['pointmaps_abs_rel']:.3f} scale_err={row['metric_scale_abs_rel']:.3f} "
                    f"t={dt:.2f}s",
                    flush=True,
                )
        with open(out_dir / f"{ds_name}_per_set.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        keys = [k for k in rows[0] if k != "scene"]
        summary["datasets"][ds_name] = {
            "n_sets": len(rows),
            "n_scenes": n_scenes,
            **{k: float(np.nanmean([r[k] for r in rows])) if not all(np.isnan([r[k] for r in rows])) else None for k in keys},
            "latency_s_median": float(np.median([r["latency_s"] for r in rows])),
        }
        print(json.dumps(summary["datasets"][ds_name], indent=1), flush=True)

    summary["peak_mps_driver_mem_gb"] = peak_mem / 1e9
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("saved", out_dir / "summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--num-views", type=int, default=8)
    ap.add_argument("--datasets", default="eth3d,scannetppv2")
    ap.add_argument("--sets-per-scene", type=int, default=10)
    ap.add_argument("--max-sets", type=int, default=0, help="debug: stop after this many sets per dataset")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"], help="bf16 = torch.autocast on MPS")
    ap.add_argument("--tag", default="", help="results sub-folder suffix (e.g. 'speed')")
    ap.add_argument("--mapa-inputs", default="images", choices=["images", "calib", "posed"],
                    help="MapAnything only: images only (default), + GT intrinsics, or + GT intrinsics and metric poses")
    ap.add_argument("--fov-crop", type=float, default=0,
                    help="ScanNet++ only: center-crop views to this horizontal FOV in degrees (0 = off); forces --workers 0")
    run(ap.parse_args())
