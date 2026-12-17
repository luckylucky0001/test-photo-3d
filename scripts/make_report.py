"""Collect every results/**/summary.json into one markdown file of full tables: results/tables.md (English) and
results/tables.zh-CN.md (Chinese), same tables and numbers.

The charts for the article are made by scripts/make_figures.py; this file is the raw-number appendix.

  envs/mapa/bin/python scripts/make_report.py
"""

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
LANG = "en"  # set per output file in main()
# Shown instead of the license recorded in older summary.json files (see docs/PRODUCTION.md, "Licenses").
LICENSE_SHOWN = {"da3_large": ("CC-BY-NC-4.0 ⚠️ disputed", "CC-BY-NC-4.0 ⚠️ 有冲突")}


def lic(m, s):
    """Weights license for model m as shown in the tables."""
    return tr(*LICENSE_SHOWN[m]) if m in LICENSE_SHOWN else s["weights_license"]


def tr(en, zh):
    """The text in the language being written."""
    return zh if LANG == "zh" else en


DS = {"eth3d_indoor": ("ETH3D indoor (7 scenes)", "ETH3D 室内（7 个场景）"),
      "eth3d_outdoor": ("ETH3D outdoor (6 scenes)", "ETH3D 室外（6 个场景）"),
      "eth3d": ("ETH3D all (13 scenes)", "ETH3D 全部（13 个场景）"),
      "scannetppv2": ("ScanNet++ v2 real rooms (10, 124° ultra-wide)", "ScanNet++ v2 真实房间（10 个，124° 超广角）")}


def ds_name(k):
    return tr(*DS[k])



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
            k = rows[0][1]['datasets'][ds]['n_sets']
            lines.append(tr(f"\n#### {ds_name(ds)} · {n} photos · {k} sets\n", f"\n#### {ds_name(ds)} · {n} 张照片 · {k} 组\n"))
            lines.append(tr("| Model | Weights license | Metric | Pose AUC@5 ↑ | Pose AUC@30 ↑ | Point map rel. error ↓ | "
                            "Depth rel. error ↓ | Scale error ↓ | **Measuring error** ↓ | Shape error ↓ | Ray error ↓ | "
                            "Median latency |",
                            "| 模型 | 权重许可 | 米制 | 位姿 AUC@5 ↑ | 位姿 AUC@30 ↑ | 点图相对误差 ↓ | "
                            "深度相对误差 ↓ | 尺度误差 ↓ | **直接测距误差** ↓ | 形状误差 ↓ | 射线误差 ↓ | 延迟中位数 |"))
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for m, s in rows:
                d = s["datasets"][ds]
                lines.append(
                    f"| {PRETTY[m]} | {lic(m, s)} | {'✅' if s['is_metric'] else '—'} "
                    f"| {fmt(d['pose_auc_5'])} | {fmt(d['pose_auc_30'])} | {fmt(d['pointmaps_abs_rel'], True)} "
                    f"| {fmt(d['z_depth_abs_rel'], True)} | {fmt(d['metric_scale_abs_rel'], True)} "
                    f"| {fmt(d['metric_dist_rel_err'], True)} | {fmt(d['shape_dist_rel_err'], True)} "
                    f"| {fmt(d['ray_dirs_err_deg'], d=2)}° | {fmt(d['latency_s_median'], d=2)} s |"
                )
    return "\n".join(lines)


def speed_table(fp32, bf16):
    lines = [tr("| Model | fp32 s / 8 photos | bf16 s / 8 photos | Speed-up | fp32 peak GPU memory (GB) | "
                "bf16 peak GPU memory (GB) | ΔAUC@5 (bf16−fp32) | Δ point map error (bf16−fp32) |",
                "| 模型 | fp32 秒 / 8 张 | bf16 秒 / 8 张 | 加速 | fp32 峰值显存 (GB) | bf16 峰值显存 (GB) | "
                "ΔAUC@5（bf16−fp32） | Δ点图误差（bf16−fp32） |"), "|---|---|---|---|---|---|---|---|"]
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
    """A results table.md; for Chinese, its table.zh-CN.md twin if there is one."""
    zh = path.with_name(path.stem + ".zh-CN.md")
    if LANG == "zh" and zh.exists():
        path = zh
    return [f"\n\n## {title}\n", path.read_text().strip()] if path.exists() else []


def arrow(x, y):
    """'a → b' for a metric-scale error, or a single dash when the model has no metric scale."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{fmt(x, True, 2)} → {fmt(y, True, 2)}"


def fov_table(full, crop):
    """ScanNet++ at the native 124-degree FOV vs the same frames center-cropped to 85 degrees."""
    rows = [tr("| Model | Pose AUC@5: 124° → 85° | AUC@30 | Ray error (°) | Shape error | Measuring error | "
               "ETH3D indoor AUC@5 (reference) |",
               "| 模型 | 位姿 AUC@5：124° → 85° | AUC@30 | 射线方向误差（°） | 形状误差 | 直接测距误差 | ETH3D 室内 AUC@5（参照） |"),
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
    rows = [tr("| Input | Dataset | Pose AUC@5 ↑ | Ray error ↓ | Shape error ↓ | Scale error ↓ | **Measuring error** ↓ |",
               "| 输入 | 数据集 | 位姿 AUC@5 ↑ | 射线误差 ↓ | 形状误差 ↓ | 尺度误差 ↓ | **直接测距误差** ↓ |"),
            "|---|---|---|---|---|---|---|"]
    for label, res in variants:
        s = res.get(("mapanything_apache", 8))
        if not s:
            continue
        for ds in ("eth3d_indoor", "eth3d_outdoor", "scannetppv2"):
            d = s["datasets"].get(ds)
            if d:
                rows.append(f"| {label} | {ds_name(ds)} | {fmt(d['pose_auc_5'])} | {fmt(d['ray_dirs_err_deg'], d=2)}° "
                            f"| {fmt(d['shape_dist_rel_err'], True)} | {fmt(d['metric_scale_abs_rel'], True)} "
                            f"| {fmt(d['metric_dist_rel_err'], True)} |")
    return "\n".join(rows)


def camscale_table(variants):
    """ETH3D, 8 views: measuring error after rescaling each model to the true camera positions (stand-in for AR)."""
    rows = [tr("| Model · input | Weights license | Dataset | Pose AUC@5 ↑ | Shape error ↓ | Measuring error, model's own "
               "scale ↓ | **Measuring error, scaled to the camera positions** ↓ | Scale error from the camera positions |",
               "| 模型 · 输入 | 权重许可 | 数据集 | 位姿 AUC@5 ↑ | 形状误差 ↓ | 模型自带尺度的直接测距误差 ↓ | "
               "**按相机位置缩放后的测距误差** ↓ | 相机位置算出的尺度偏差 |"), "|---|---|---|---|---|---|---|---|"]
    for label, res, m in variants:
        s = res.get((m, 8))
        if not s:
            continue
        for ds in ("eth3d_indoor", "eth3d_outdoor"):
            d = s["datasets"].get(ds)
            if d and d.get("cam_scaled_dist_rel_err") is not None:
                rows.append(f"| {label} | {lic(m, s)} | {ds_name(ds)} | {fmt(d['pose_auc_5'])} "
                            f"| {fmt(d['shape_dist_rel_err'], True)} | {fmt(d['metric_dist_rel_err'], True)} "
                            f"| **{fmt(d['cam_scaled_dist_rel_err'], True)}** | {fmt(d['cam_scale_abs_rel'], True)} |")
    return "\n".join(rows)


def build(res):
    """The whole report in LANG."""
    parts = [tr("**English** | [简体中文](tables.zh-CN.md)\n", "[English](tables.md) | **简体中文**\n"),
             tr("# Full results\n", "# 完整数据\n"),
             tr("Generated by `scripts/make_report.py` from the summary.json files under `results/`. Charts and "
                "discussion: [docs/ARTICLE.md](../docs/ARTICLE.md).\n",
                "由 `scripts/make_report.py` 从 `results/` 下的 summary.json 自动生成。图表与解读见 "
                "[docs/ARTICLE.zh-CN.md](../docs/ARTICLE.zh-CN.md)。\n"),
             tr("## 1. Dense multi-view geometry (MapAnything benchmark protocol, Apple M6, MPS, fp32)\n",
                "## 1. 稠密多视角几何（MapAnything 基准协议，Apple M6，MPS，fp32）\n"),
             tr("ETH3D indoor = delivery_area, kicker, office, pipes, relief, relief_2, terrains (judged from the "
                "photos). Every model gets **photos only**. The first MapAnything results mistakenly used the "
                "dataset's ground-truth intrinsics, depth and poses; they are void and kept for comparison in "
                "[dense_n_view_mapa_gt_inputs/](dense_n_view_mapa_gt_inputs). 16 photos were run only for "
                "MapAnything-Apache on ETH3D; scenes with fewer than 16 photos (meadow 15, pipes 14) are sampled "
                "with repeats, following the official sampling rule.\n",
                "ETH3D 室内 = delivery_area、kicker、office、pipes、relief、relief_2、terrains（按照片判定）。"
                "所有模型都**只给照片**。MapAnything 第一版结果误用了数据集附带的真值内参、深度和位姿，"
                "已作废，留在 [dense_n_view_mapa_gt_inputs/](dense_n_view_mapa_gt_inputs/README.zh-CN.md) 对照。"
                "16 张照片只跑了 MapAnything-Apache 和 ETH3D；照片不足 16 张的场景（meadow 15、pipes 14）按官方采样规则重复抽取。\n"),
             accuracy_tables(res)]
    calib, posed = load("dense_n_view_calib"), load("dense_n_view_posed")
    if calib or posed:
        parts += [tr("\n\n## 1b. Giving MapAnything-Apache extra inputs (8 photos, 5 sets per scene)\n",
                     "\n\n## 1b. 给 MapAnything-Apache 额外信息（8 张照片，每个场景 5 组）\n"),
                  tr("Ground-truth intrinsics stand in for the focal length in a phone photo's EXIF; ground-truth "
                     "intrinsics + metric camera poses stand in for ARKit / ARCore tracking (without their drift, so "
                     "this is an upper bound).\n",
                     "真值内参相当于手机照片 EXIF 里的焦距；真值内参 + 米制相机位姿相当于 ARKit / ARCore 的跟踪结果"
                     "（但没有它们的漂移，是上限）。\n"),
                  inputs_table([(tr("Photos only", "只给照片"), res),
                                (tr("+ ground-truth intrinsics", "+ 真值内参"), calib),
                                (tr("+ ground-truth intrinsics + metric poses", "+ 真值内参 + 米制位姿"), posed)])]
    cs, csp = load("dense_n_view_camscale"), load("dense_n_view_camscale_posed")
    if cs or csp:
        only = tr("photos only", "只给照片")
        parts += [tr("\n\n## 1c. Scaled to the camera positions (simulating scale from phone AR; ETH3D, 8 photos, "
                     "5 sets per scene)\n",
                     "\n\n## 1c. 按相机位置缩放（模拟手机 AR 提供尺度；ETH3D，8 张照片，每个场景 5 组）\n"),
                  tr("The model output is scaled as a whole so that the predicted camera centers match the true "
                     "camera centers (real AR drifts by 1–2%, so this is an upper bound). This also works for models "
                     "that do not output metric scale.\n",
                     "把模型输出整体缩放，使预测的相机中心分布和真实相机中心一致（真实 AR 会有 1–2% 漂移，这里是上限）。"
                     "对不输出米制尺度的模型也适用。\n"),
                  camscale_table([(f"DA3-Large-1.1 · {only}", cs, "da3_large"),
                                  (f"DA3-Giant-1.1 · {only}", cs, "da3_giant"),
                                  (f"MapAnything-Apache · {only}", cs, "mapanything_apache"),
                                  (tr("MapAnything-Apache · + ground-truth intrinsics and metric poses",
                                      "MapAnything-Apache · + 真值内参和米制位姿"), csp, "mapanything_apache")])]
    fp32, bf16 = load("dense_n_view_speed_fp32"), load("dense_n_view_speed_bf16")
    if fp32:
        parts += [tr("\n\n## 2. Speed and half precision (ScanNet++, 8 photos, 2 sets per room, nothing else running "
                     "on the machine)\n",
                     "\n\n## 2. 速度与半精度（ScanNet++，8 张照片，每个房间 2 组，机器上无其他任务）\n"),
                  speed_table(fp32, bf16)]
    eb = load("dense_n_view_bf16_eth3d")
    if ("mapanything_apache", 8) in eb:
        parts += [tr("\n\n## 2b. MapAnything-Apache on ETH3D in bf16 (deploy default)\n",
                     "\n\n## 2b. MapAnything-Apache 在 ETH3D 上用 bf16（部署默认）\n"), accuracy_tables(eb)]
    parts += text_block(tr("3. SpatialLM1.1-Qwen-0.5B · SpatialLM-Testset, 107 scenes · official random sampling",
                           "3. SpatialLM1.1-Qwen-0.5B · SpatialLM-Testset 107 个场景 · 官方随机采样"),
                        RES / "spatiallm" / "eval_full.txt")
    parts += text_block(tr("4. Same · greedy decoding", "4. 同上 · 贪心解码"), RES / "spatiallm" / "eval_full_greedy.txt")
    parts += md_block(tr("5. “Does it fit?” agreement with the human layout (107 scenes)",
                         "5. “放得下吗”与人工布局的一致性（107 个场景）"), RES / "fit_eval" / "full" / "table.md")
    parts += md_block(tr("6. Same · first 50 scenes, random sampling vs greedy vs a 5-sample vote",
                         "6. 同上 · 前 50 个场景，比较随机采样、贪心与 5 次投票"), RES / "fit_eval" / "vote50" / "table.md")
    parts += md_block(tr("7. Obstacle source: SpatialLM furniture boxes / point-cloud occupancy / answer only when both "
                         "agree (last 77 scenes, parameters chosen on the first 30)",
                         "7. 障碍物来源：SpatialLM 家具框 / 点云占地 / 两者一致才回答（后 77 个场景，参数在前 30 个上选定）"),
                      RES / "fit_eval" / "occupancy" / "table.md")
    for name, title in (("pred", tr("random sampling", "随机采样")),
                        ("pred_greedy", tr("greedy · Mac GPU bf16", "贪心 · Mac GPU bf16")),
                        ("pred_greedy_cpu_fp32", tr("greedy · CPU fp32", "贪心 · CPU fp32")),
                        ("pred_greedy_flip", tr("greedy · sparse-conv kernels mirrored (control: what a wrong "
                                                "orientation does)", "贪心 · 稀疏卷积核镜像（对照：方向错了会怎样）"))):
        parts += text_block(tr(f"8. SpatialLM debugging · first 30 scenes · {title}",
                               f"8. SpatialLM 排查 · 前 30 个场景 · {title}"),
                            RES / "spatiallm" / f"eval_subset30_{name}.txt")
    for name in ("pred", "pred_seed1", "pred_seed2", "pred_seed3", "pred_greedy"):
        parts += text_block(tr(f"9. SpatialLM debugging · first 50 scenes · {name} (pred = seed 0)",
                               f"9. SpatialLM 排查 · 前 50 个场景 · {name}（pred = 种子 0）"),
                            RES / "spatiallm" / f"eval_subset50_{name}.txt")
    parts += md_block(tr("10. Room size vs laser scan (16 photos)", "10. 房间尺寸 vs 激光扫描（16 张照片）"),
                      RES / "room_size" / "table.md")
    parts += md_block(tr("10b. Same + AR poses (ground-truth intrinsics and metric camera poses simulate ARKit / ARCore; "
                         "the result is scaled to meters by the camera positions)",
                         "10b. 同上 + AR 位姿（真值内参和米制相机位姿模拟 ARKit / ARCore，结果按相机位置缩放到米）"),
                      RES / "room_size_ar" / "table.md")
    parts += md_block(tr("11. Number of photos and overall scale (8 / 16 / 32 photos)",
                         "11. 照片张数与整体尺度（8 / 16 / 32 张）"), RES / "room_size_views" / "table.md")
    parts += md_block(tr("13. Does an overall scale error alone flip the fit verdict? (simulation, 107 human-annotated "
                         "rooms × 5 furniture items × 11 measured scale factors)",
                         "13. 只有整体尺度误差时摆放判断会不会翻转（模拟，107 个人工标注房间 × 5 种家具 × 11 个实测尺度）"),
                      RES / "fit_eval" / "scale" / "table.md")
    crop = load("dense_n_view_fov85")
    if crop:
        parts += [tr("\n\n## 12. Field-of-view control: the same ScanNet++ photos center-cropped to 85° (8 photos, "
                     "5 sets per room)\n",
                     "\n\n## 12. 视场角对照实验：ScanNet++ 同一批照片中心裁成 85°（8 张，每个房间 5 组）\n"),
                  tr("Same rooms, same sampled photos, same 518×336 input; only the 124° originals are center-cropped "
                     "at full resolution to 85° horizontal (1752×1168 → 848×565, intrinsics and depth ground truth "
                     "cropped to match). Cropping also reduces the overlap between photos.\n",
                     "同样的房间、同样抽中的照片、同样的 518×336 输入，只把 124° 的原图在原分辨率下居中裁成水平 85°"
                     "（1752×1168 → 848×565，内参与深度真值同步裁剪）。裁剪也让照片之间的重叠变少。\n"),
                  fov_table(res, crop)]
    return "\n".join(parts) + "\n"


def main():
    global LANG
    res = load()
    for LANG, name in (("en", "tables.md"), ("zh", "tables.zh-CN.md")):
        (RES / name).write_text(build(res))
    old_png = RES / "accuracy.png"
    if old_png.exists():
        old_png.unlink()
    print((RES / "tables.md").read_text())
    print("written:", RES / "tables.md", "and", RES / "tables.zh-CN.md")


if __name__ == "__main__":
    main()
