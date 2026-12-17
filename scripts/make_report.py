"""Collect every results/**/summary.json into one markdown file of full tables (results/tables.md).

The charts for the article are made by scripts/make_figures.py; this file is the raw-number appendix."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ORDER = ["mapanything", "mapanything_apache", "da3_nested", "da3_giant", "da3_large", "vggt", "pi3", "worldmirror",
         "anysplat"]
PRETTY = {
    "mapanything": "MapAnything",
    "mapanything_apache": "MapAnything-Apache",
    "da3_nested": "DA3-Nested-Giant-Large-1.1",
    "da3_giant": "DA3-Giant-1.1",
    "da3_large": "DA3-Large-1.1",
    "vggt": "VGGT-1B",
    "pi3": "Pi3",
    "worldmirror": "WorldMirror",
    "anysplat": "AnySplat",
}
DS = {"eth3d_indoor": "ETH3D 室内（7 个场景）", "eth3d_outdoor": "ETH3D 室外（6 个场景）",
      "eth3d": "ETH3D 全部（13 个场景）", "scannetppv2": "ScanNet++ v2 真实房间（10 个，124° 超广角）"}


def load(sub="dense_n_view"):
    from make_figures import add_subsets  # same indoor/outdoor split as the charts

    out = {}
    for f in sorted((RES / sub).glob("*/*v/summary.json")):
        s = json.loads(f.read_text())
        add_subsets(s, f.parent)
        out[(s["model"], s["num_views"])] = s
    return out


def fmt(x, pct=False, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.{d}f}%" if pct else f"{x:.{d}f}"


def accuracy_tables(res):
    lines = []
    views = sorted({n for _, n in res})
    for n in sorted(views, reverse=True):
        for ds in DS:
            rows = [(m, res[(m, n)]) for m in ORDER if (m, n) in res and ds in res[(m, n)]["datasets"]]
            if not rows:
                continue
            lines.append(f"\n#### {DS[ds]} · {n} 张照片 · {rows[0][1]['datasets'][ds]['n_sets']} 组\n")
            lines.append("| 模型 | 权重许可 | 米制 | 位姿 AUC@5 ↑ | 位姿 AUC@30 ↑ | 点图相对误差 ↓ | "
                         "深度相对误差 ↓ | 尺度误差 ↓ | **直接测距误差** ↓ | 形状误差 ↓ | 射线误差 ↓ | 延迟中位数 |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for m, s in rows:
                d = s["datasets"][ds]
                lines.append(
                    f"| {PRETTY[m]} | {s['weights_license']} | {'✅' if s['is_metric'] else '—'} "
                    f"| {fmt(d['pose_auc_5'])} | {fmt(d['pose_auc_30'])} | {fmt(d['pointmaps_abs_rel'], True)} "
                    f"| {fmt(d['z_depth_abs_rel'], True)} | {fmt(d['metric_scale_abs_rel'], True)} "
                    f"| {fmt(d['metric_dist_rel_err'], True)} | {fmt(d['shape_dist_rel_err'], True)} "
                    f"| {fmt(d['ray_dirs_err_deg'], d=2)}° | {fmt(d['latency_s_median'], d=2)} s |"
                )
    return "\n".join(lines)


def speed_table(fp32, bf16):
    lines = ["| 模型 | fp32 秒 / 8 张 | bf16 秒 / 8 张 | 加速 | fp32 峰值显存 (GB) | bf16 峰值显存 (GB) | "
             "ΔAUC@5（bf16−fp32） | Δ点图误差（bf16−fp32） |", "|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        a, b = fp32.get((m, 8)), bf16.get((m, 8))
        if not a:
            continue
        da = a["datasets"]["scannetppv2"]
        la = da["latency_s_median"]
        if b:
            db = b["datasets"]["scannetppv2"]
            lb = db["latency_s_median"]
            lines.append(f"| {PRETTY[m]} | {la:.2f} | {lb:.2f} | {la / lb:.2f}× | {a['peak_mps_driver_mem_gb']:.1f} "
                         f"| {b['peak_mps_driver_mem_gb']:.1f} "
                         f"| {db['pose_auc_5'] - da['pose_auc_5']:+.1f} "
                         f"| {(db['pointmaps_abs_rel'] - da['pointmaps_abs_rel']) * 100:+.2f} pt |")
        else:
            lines.append(f"| {PRETTY[m]} | {la:.2f} | — | — | {a['peak_mps_driver_mem_gb']:.1f} | — | — | — |")
    return "\n".join(lines)


def text_block(title, path):
    return [f"\n\n## {title}\n", "```", path.read_text().strip(), "```"] if path.exists() else []


def md_block(title, path):
    return [f"\n\n## {title}\n", path.read_text().strip()] if path.exists() else []


def arrow(x, y):
    """'a → b' for a metric-scale error, or a single dash when the model has no metric scale."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{fmt(x, True, 2)} → {fmt(y, True, 2)}"


def fov_table(full, crop):
    """ScanNet++ at the native 124-degree FOV vs the same frames center-cropped to 85 degrees."""
    rows = ["| 模型 | 位姿 AUC@5：124° → 85° | AUC@30 | 射线方向误差（°） | 形状误差 | 直接测距误差 | ETH3D 室内 AUC@5（参照） |",
            "|---|---|---|---|---|---|---|"]
    for m in ORDER:
        if (m, 8) not in crop or (m, 8) not in full:
            continue
        a, c = full[(m, 8)]["datasets"]["scannetppv2"], crop[(m, 8)]["datasets"]["scannetppv2"]
        e = full[(m, 8)]["datasets"].get("eth3d_indoor", {})
        rows.append(f"| {PRETTY[m]} | {fmt(a['pose_auc_5'])} → **{fmt(c['pose_auc_5'])}** | "
                    f"{fmt(a['pose_auc_30'])} → {fmt(c['pose_auc_30'])} | "
                    f"{fmt(a['ray_dirs_err_deg'], d=2)} → {fmt(c['ray_dirs_err_deg'], d=2)} | "
                    f"{fmt(a['shape_dist_rel_err'], True, 2)} → {fmt(c['shape_dist_rel_err'], True, 2)} | "
                    f"{arrow(a['metric_dist_rel_err'], c['metric_dist_rel_err'])} | "
                    f"{fmt(e.get('pose_auc_5'))} |")
    return "\n".join(rows)


def inputs_table(variants):
    """MapAnything-Apache, 8 views: images only vs extra geometric inputs (GT intrinsics, GT metric poses)."""
    rows = ["| 输入 | 数据集 | 位姿 AUC@5 ↑ | 射线误差 ↓ | 形状误差 ↓ | 尺度误差 ↓ | **直接测距误差** ↓ |",
            "|---|---|---|---|---|---|---|"]
    for label, res in variants:
        s = res.get(("mapanything_apache", 8))
        if not s:
            continue
        for ds in ("eth3d_indoor", "eth3d_outdoor", "scannetppv2"):
            d = s["datasets"].get(ds)
            if d:
                rows.append(f"| {label} | {DS[ds]} | {fmt(d['pose_auc_5'])} | {fmt(d['ray_dirs_err_deg'], d=2)}° "
                            f"| {fmt(d['shape_dist_rel_err'], True)} | {fmt(d['metric_scale_abs_rel'], True)} "
                            f"| {fmt(d['metric_dist_rel_err'], True)} |")
    return "\n".join(rows)


def camscale_table(variants):
    """ETH3D, 8 views: measuring error after rescaling each model to the true camera positions (stand-in for AR)."""
    rows = ["| 模型 · 输入 | 权重许可 | 数据集 | 位姿 AUC@5 ↑ | 形状误差 ↓ | 模型自带尺度的直接测距误差 ↓ | "
            "**按相机位置缩放后的测距误差** ↓ | 相机位置算出的尺度偏差 |", "|---|---|---|---|---|---|---|---|"]
    for label, res, m in variants:
        s = res.get((m, 8))
        if not s:
            continue
        for ds in ("eth3d_indoor", "eth3d_outdoor"):
            d = s["datasets"].get(ds)
            if d and d.get("cam_scaled_dist_rel_err") is not None:
                rows.append(f"| {label} | {s['weights_license']} | {DS[ds]} | {fmt(d['pose_auc_5'])} "
                            f"| {fmt(d['shape_dist_rel_err'], True)} | {fmt(d['metric_dist_rel_err'], True)} "
                            f"| **{fmt(d['cam_scaled_dist_rel_err'], True)}** | {fmt(d['cam_scale_abs_rel'], True)} |")
    return "\n".join(rows)


def main():
    res = load()
    parts = ["# 完整数据\n",
             "由 `scripts/make_report.py` 从 `results/` 下的 summary.json 自动生成。图表与解读见 "
             "[docs/ARTICLE.md](../docs/ARTICLE.md)。\n",
             "## 1. 稠密多视角几何（MapAnything 基准协议，Apple M6，MPS，fp32）\n",
             "ETH3D 室内 = delivery_area、kicker、office、pipes、relief、relief_2、terrains（按照片判定）。"
             "所有模型都**只给照片**。MapAnything 第一版结果误用了数据集附带的真值内参、深度和位姿，"
             "已作废，留在 [dense_n_view_mapa_gt_inputs/](dense_n_view_mapa_gt_inputs) 对照。"
             "16 张照片只跑了 MapAnything-Apache 和 ETH3D；照片不足 16 张的场景（meadow 15、pipes 14）按官方采样规则重复抽取。\n",
             accuracy_tables(res)]
    calib, posed = load("dense_n_view_calib"), load("dense_n_view_posed")
    if calib or posed:
        parts += ["\n\n## 1b. 给 MapAnything-Apache 额外信息（8 张照片，每个场景 5 组）\n",
                  "真值内参相当于手机照片 EXIF 里的焦距；真值内参 + 米制相机位姿相当于 ARKit / ARCore 的跟踪结果"
                  "（但没有它们的漂移，是上限）。\n",
                  inputs_table([("只给照片", res), ("+ 真值内参", calib), ("+ 真值内参 + 米制位姿", posed)])]
    cs, csp = load("dense_n_view_camscale"), load("dense_n_view_camscale_posed")
    if cs or csp:
        parts += ["\n\n## 1c. 按相机位置缩放（模拟手机 AR 提供尺度；ETH3D，8 张照片，每个场景 5 组）\n",
                  "把模型输出整体缩放，使预测的相机中心分布和真实相机中心一致（真实 AR 会有 1–2% 漂移，这里是上限）。"
                  "对不输出米制尺度的模型也适用。\n",
                  camscale_table([("DA3-Large-1.1 · 只给照片", cs, "da3_large"),
                                  ("DA3-Giant-1.1 · 只给照片", cs, "da3_giant"),
                                  ("MapAnything-Apache · 只给照片", cs, "mapanything_apache"),
                                  ("MapAnything-Apache · + 真值内参和米制位姿", csp, "mapanything_apache")])]
    fp32, bf16 = load("dense_n_view_speed_fp32"), load("dense_n_view_speed_bf16")
    if fp32:
        parts += ["\n\n## 2. 速度与半精度（ScanNet++，8 张照片，每个房间 2 组，机器上无其他任务）\n",
                  speed_table(fp32, bf16)]
    eb = load("dense_n_view_bf16_eth3d")
    if ("mapanything_apache", 8) in eb:
        parts += ["\n\n## 2b. MapAnything-Apache 在 ETH3D 上用 bf16（部署默认）\n", accuracy_tables(eb)]
    parts += text_block("3. SpatialLM1.1-Qwen-0.5B · SpatialLM-Testset 107 个场景 · 官方随机采样",
                        RES / "spatiallm" / "eval_full.txt")
    parts += text_block("4. 同上 · 贪心解码", RES / "spatiallm" / "eval_full_greedy.txt")
    parts += md_block("5. “放得下吗”与人工布局的一致性（107 个场景）", RES / "fit_eval" / "full" / "table.md")
    parts += md_block("6. 同上 · 前 50 个场景，比较随机采样、贪心与 5 次投票", RES / "fit_eval" / "vote50" / "table.md")
    parts += md_block("7. 障碍物来源：SpatialLM 家具框 / 点云占地 / 两者一致才回答（后 77 个场景，参数在前 30 个上选定）",
                      RES / "fit_eval" / "occupancy" / "table.md")
    for name, title in (("pred", "随机采样"), ("pred_greedy", "贪心 · Mac GPU bf16"),
                        ("pred_greedy_cpu_fp32", "贪心 · CPU fp32"), ("pred_greedy_flip", "贪心 · 稀疏卷积核镜像（对照：方向错了会怎样）")):
        parts += text_block(f"8. SpatialLM 排查 · 前 30 个场景 · {title}", RES / "spatiallm" / f"eval_subset30_{name}.txt")
    for name in ("pred", "pred_seed1", "pred_seed2", "pred_seed3", "pred_greedy"):
        parts += text_block(f"9. SpatialLM 排查 · 前 50 个场景 · {name}（pred = 种子 0）", RES / "spatiallm" / f"eval_subset50_{name}.txt")
    parts += md_block("10. 房间尺寸 vs 激光扫描（16 张照片）", RES / "room_size" / "table.md")
    parts += md_block("10b. 同上 + AR 位姿（真值内参和米制相机位姿模拟 ARKit / ARCore，结果按相机位置缩放到米）",
                      RES / "room_size_ar" / "table.md")
    parts += md_block("11. 照片张数与整体尺度（8 / 16 / 32 张）", RES / "room_size_views" / "table.md")
    parts += md_block("13. 只有整体尺度误差时摆放判断会不会翻转（模拟，107 个人工标注房间 × 5 种家具 × 11 个实测尺度）",
                      RES / "fit_eval" / "scale" / "table.md")
    crop = load("dense_n_view_fov85")
    if crop:
        parts += ["\n\n## 12. 视场角对照实验：ScanNet++ 同一批照片中心裁成 85°（8 张，每个房间 5 组）\n",
                  "同样的房间、同样抽中的照片、同样的 518×336 输入，只把 124° 的原图在原分辨率下居中裁成水平 85°"
                  "（1752×1168 → 848×565，内参与深度真值同步裁剪）。裁剪也让照片之间的重叠变少。\n",
                  fov_table(res, crop)]
    (RES / "tables.md").write_text("\n".join(parts) + "\n")
    old_png = RES / "accuracy.png"
    if old_png.exists():
        old_png.unlink()
    print((RES / "tables.md").read_text())


if __name__ == "__main__":
    main()
