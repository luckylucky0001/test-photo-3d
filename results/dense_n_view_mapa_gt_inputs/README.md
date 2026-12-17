**English** | [简体中文](README.zh-CN.md)

# Invalidated MapAnything results (ground-truth inputs used by mistake)

These are the first-version benchmark results for MapAnything / MapAnything-Apache, and they **cannot be compared with the other models**:
the weight config on HF turns on all geometric inputs by default (the probabilities for intrinsics, depth and poses are all 1), and the benchmark dataset ships every photo with
its ground-truth ray directions (= ground-truth intrinsics) and ground-truth depth (`depth_along_ray`). The first-version benchmark code loaded the model with `from_pretrained` and
fed it the whole batch as-is, so the model used the ground-truth intrinsics and ground-truth depth.

Fixed on 2026-12-17: after loading, `bench/dense_n_view_mps.py` calls `_configure_geometric_input_config` and by default gives images only
(`--mapa-inputs images`), the same protocol as the other models; `--mapa-inputs calib` additionally gives only the ground-truth intrinsics. The final results were regenerated in
`results/dense_n_view/` and the other directories. These files are kept only to compare the results before and after the fix.

The deployment code `deploy/recon.py` goes through `model.infer()` and passes only images, so it is not affected; the conclusions on room size (results/room_size*),
the Mac GPU vs CPU comparison and the end-to-end example are not affected either.
