"""Architecture + evaluation-setup diagrams for docs/ (light and dark SVG).

English goes to docs/figures/<name>.svg, Chinese to docs/figures/zh/<name>.svg (same names; only the text differs).
--preview DIR also writes PNGs to DIR/en/ and DIR/zh/.

  envs/mapa/bin/python scripts/make_diagrams.py [--lang {en,zh,both}] [--preview DIR]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import THEMES, arrow, box, canvas, chip, save, text  # noqa: E402

FIGS = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT = FIGS  # set per language in __main__: docs/figures (en) or docs/figures/zh (zh)
LANG = "en"


def tr(en, zh):
    """The text in the language being drawn."""
    return zh if LANG == "zh" else en


KIND = {"input": ("Input", "输入"), "model": ("Model", "模型"), "geometry": ("Geometry", "几何"),
        "process": ("Processing", "处理"), "output": ("Output", "输出"), "optional": ("Optional", "可选")}


def stage(ax, t, x, y, w, h, kind, title, body, metric=None, dashed=False):
    """A pipeline stage card: coloured kind-chip, title, body lines, optional metric footer."""
    color = {"input": t["muted"], "model": t["s"][0], "geometry": t["s"][2], "process": t["s"][2],
             "output": t["s"][1], "optional": t["muted"]}[kind]
    card = box(ax, t, x, y, w, h, fill=t["bg"], edge=t["border"], lw=1.0, dashed=dashed)
    bar = box(ax, t, x, y, w, 5, fill=color, edge=color, lw=0, r=0, z=3)  # accent strip, clipped to the card
    bar.set_clip_path(card)
    chip(ax, t, x + 12, y + 14, tr(*KIND[kind]), color)
    text(ax, t, x + 14, y + 44, title, size=14, weight="bold")
    text(ax, t, x + 14, y + 68, body, size=11.5, color=t["ink2"])
    if metric:
        ax.plot([x + 14, x + w - 14], [y + h - 34, y + h - 34], color=t["grid"], lw=1, zorder=4)
        text(ax, t, x + 14, y + h - 25, metric, size=11, color=t["ink"])


def architecture(theme, preview):
    t = THEMES[theme]
    W, H = 1280, 660
    fig, ax = canvas(t, W, H)
    text(ax, t, 40, 30, tr("Photos → metric room model → does the furniture fit?", "照片 → 米制房间模型 → 家具放得下吗"),
         size=22, weight="bold")
    text(ax, t, 40, 66, tr("Runs fully offline on the machine: Apple Silicon GPU (MPS) or CPU only; the same code also "
                           "runs on a CUDA server",
                           "全部在本机离线运行：Apple Silicon GPU（MPS）或纯 CPU；同一份代码也能跑在 CUDA 服务器上"),
         size=13, color=t["ink2"])

    y, h, w, gap, x0 = 112, 176, 212, 40, 40
    xs = [x0 + i * (w + gap) for i in range(5)]
    stage(ax, t, xs[0], y, w, h, "input", tr("Photos + AR poses", "房间照片 + AR 位姿"),
          tr("20–30 overlapping photos\nARKit / ARCore records the\nintrinsics and metric camera\nposes; no LiDAR needed",
             "20–30 张，彼此有重叠\nARKit / ARCore 记下内参\n和米制相机位姿，不需要 LiDAR"))
    stage(ax, t, xs[1], y, w, h, "model", "MapAnything-Apache",
          tr("Photos + intrinsics + AR poses\n→ dense point cloud, scaled\nto metric by the AR camera\npositions; Apache-2.0",
             "照片 + 内参 + AR 位姿\n→ 稠密点云，按 AR 相机\n位置缩放到米；Apache-2.0"),
          tr("GPU ≈ 2.4 s (bf16) · CPU ≈ 14 s", "GPU ≈ 2.4 s（bf16）· CPU ≈ 14 s"))
    stage(ax, t, xs[2], y, w, h, "geometry", tr("Gravity / Manhattan", "重力 / 曼哈顿对齐"),
          tr("Alignment: camera orientation\ngives “up”, wall normals give\nthe room's heading; floor at 0,\nunits: meters",
             "相机朝向定“上”\n墙面法向定房间朝向\n地面归零，单位：米"))
    stage(ax, t, xs[3], y, w, h, "model", "SpatialLM 1.1 · 0.5B",
          tr("Point cloud → structured layout:\nwalls · doors · windows ·\nfurniture boxes\nWeights CC-BY-NC",
             "点云 → 结构化布局\n墙 · 门 · 窗 · 家具框\n权重 CC-BY-NC"),
          tr("GPU ≈ 4–7 s · CPU ≈ 9–12 s", "GPU ≈ 4–7 s · CPU ≈ 9–12 s"))
    stage(ax, t, xs[4], y, w, h, "geometry", tr("Fit check", "摆放检查"),
          tr("Looks for free space along\neach wall of the 2D floor plan\nObstacles: ① furniture boxes\n"
             "② point-cloud occupancy\nAnswers only if both agree",
             "2D 平面图上逐面墙找空位\n障碍①家具框 ②点云占地\n两个意见一致才回答"))
    for i in range(4):
        arrow(ax, t, (xs[i] + w + 4, y + h / 2), (xs[i + 1] - 4, y + h / 2))

    # second row: product dimensions in, verdict out, optional photoreal branch
    y2, h2 = 340, tr(128, 112)  # English bodies need a third line
    stage(ax, t, xs[3], y2, w, h2, "input", tr("Product size L×W×H", "商品尺寸 L×W×H"),
          tr("Taken from the product\ncatalog; sizes from image-\nto-3D models are not trusted",
             "直接用商品库里的长宽高\n不信图生 3D 的尺寸"))
    ym = (y + h + y2) / 2
    ax.plot([xs[3] + w - 40, xs[3] + w - 40, xs[4] + w * 0.25], [y2 - 4, ym, ym], color=t["ink2"], lw=1.5,
            solid_joinstyle="round", zorder=1)
    arrow(ax, t, (xs[4] + w * 0.25, ym), (xs[4] + w * 0.25, y + h + 4))
    stage(ax, t, xs[4], y2, w, h2, "output", tr("Verdict JSON", "结论 JSON"),
          tr("“Fits”, “does not fit” or\n“please check” · which wall ·\nroom size and ceiling height",
             "放得下 / 放不下 / 请确认\n靠哪面墙放 · 房间长宽与层高"))
    arrow(ax, t, (xs[4] + w * 0.78, y + h + 4), (xs[4] + w * 0.78, y2 - 4))
    stage(ax, t, xs[1], y2, w + gap + w, h2, "optional", tr("Photoreal walkthrough: 3D Gaussians", "逼真漫游：3D 高斯渲染"),
          tr("WorldMirror / AnySplat can also output Gaussians;\nrendering needs an NVIDIA GPU (gsplat).\n"
             "Not needed to decide whether something fits",
             "WorldMirror / AnySplat 可同时输出高斯；渲染需 NVIDIA GPU（gsplat）\n判断放不放得下用不到这一步"), dashed=True)
    arrow(ax, t, (xs[1] + w / 2, y + h + 4), (xs[1] + w / 2, y2 - 4), dashed=True)

    # runtime band
    yb = 492
    box(ax, t, 40, yb, W - 80, 136, fill=t["plane"], edge=t["plane"], lw=0, r=12, z=1)
    text(ax, t, 60, yb + 18, tr("Deployment and runtime", "部署与运行"), size=13, weight="bold")
    cols = [
        (tr("Command line", "命令行"),
         tr("deploy/recon.py   photos → points.ply + cameras.json\ndeploy/layout.py  point cloud → layout + fit check",
            "deploy/recon.py   照片 → points.ply + cameras.json\ndeploy/layout.py  点云 → 布局 + 摆放检查")),
        (tr("Local HTTP API (optional)", "本机 HTTP 接口（可选）"),
         tr("deploy/serve.py  listens on 127.0.0.1 only\nruns in the foreground, Ctrl-C to quit, no autostart",
            "deploy/serve.py  只监听 127.0.0.1\n前台运行，Ctrl-C 退出，不开机自启")),
        (tr("Runtime", "运行时"),
         tr("PyTorch 2.15 · MPS / CPU / CUDA\noffline: HF_HUB_OFFLINE, weights in ~/.cache/huggingface",
            "PyTorch 2.15 · MPS / CPU / CUDA\n断网可用：HF_HUB_OFFLINE，权重在 ~/.cache/huggingface")),
    ]
    cw = (W - 80 - 40 - 2 * 20) / 3
    for i, (head, body) in enumerate(cols):
        cx = 60 + i * (cw + 20)
        box(ax, t, cx, yb + 46, cw, 74, fill=t["bg"], edge=t["border"], lw=0.8, r=8, z=2)
        text(ax, t, cx + 14, yb + 56, head, size=12, weight="bold")
        text(ax, t, cx + 14, yb + 78, body, size=11, color=t["ink2"])
    save(fig, OUT / "architecture", theme, preview)


def eval_setup(theme, preview):
    t = THEMES[theme]
    W, H = 1280, 640
    fig, ax = canvas(t, W, H)
    text(ax, t, 40, 30, tr("How the evaluation works", "评测怎么做的"), size=22, weight="bold")
    text(ax, t, 40, 66, tr("Public benchmarks anyone can download; official data splits and metric code; fully offline "
                           "(offline mode + proxy pointed at a closed port)",
                           "公开、个人可下载的基准；官方数据划分与指标代码；全程断网（离线模式 + 代理指向关闭端口）"),
         size=13, color=t["ink2"])

    def lane(y, h, ds, mid, models, metrics):
        stage(ax, t, 40, y, 270, h, "input", ds[0], ds[1])
        stage(ax, t, 350, y, 270, h, "process", mid[0], mid[1])
        stage(ax, t, 660, y, 270, h, "model", models[0], models[1])
        stage(ax, t, 970, y, 270, h, "output", metrics[0], metrics[1])
        for x in (310, 620, 930):
            arrow(ax, t, (x + 4, y + h / 2), (x + 36, y + h / 2))

    lane(108, 156,
         ("ETH3D + ScanNet++ v2",
          tr("ETH3D: 13 scenes, laser-scan ground truth\nScanNet++: 10 real rooms (test set)\n"
             "MapAnything's official benchmark data",
             "ETH3D：13 个场景，激光扫描真值\nScanNet++：10 个真实房间（测试集）\nMapAnything 官方基准数据")),
         (tr("Multi-view sampling", "多视角采样"),
          tr("8 or 4 photos picked by covisibility\n5 sets per scene, fixed random seed 777\nResolution 518×336\n"
             "Control: same photos cropped to 85° FOV",
             "按共视关系抽 8 张 / 4 张\n每场景 5 组，固定随机种子 777\n分辨率 518×336\n对照：同一批照片裁成 85° 视场角")),
         (tr("9 reconstruction models", "9 个重建模型"),
          tr("MapAnything ×2 · DA3 ×3\nVGGT · Pi3 · WorldMirror · AnySplat\nAll wrapped in the same interface",
             "MapAnything ×2 · DA3 ×3\nVGGT · Pi3 · WorldMirror · AnySplat\n统一适配到同一接口")),
         (tr("Geometry metrics", "几何指标"),
          tr("Pose AUC@5° / @30°\nPoint map / depth relative error\nMetric scale error · measuring error (new)\n"
             "Latency · peak memory",
             "位姿 AUC@5° / @30°\n点图 / 深度相对误差\n米制尺度误差 · 测距误差（新增）\n延迟 · 峰值内存")))
    lane(292, 140,
         ("SpatialLM-Testset",
          tr("107 indoor point clouds\n(from monocular video, noisy)\n"
             "+ human-annotated walls, doors,\nwindows and furniture",
             "107 个室内点云\n（单目视频重建，噪声大）\n+ 人工标注的墙门窗与家具")),
         (tr("Decoding", "解码方式"),
          tr("Official random sampling (temperature 0.6)\nGreedy decoding (deterministic)\nVote over 5 samples",
             "官方随机采样（温度 0.6）\n贪心解码（确定性）\n5 次采样投票")),
         ("SpatialLM 1.1",
          tr("0.5B parameters\nSparse convolution rewritten in pure\nPyTorch for the Mac; ~1e-5 from\n"
             "PyTorch's built-in 3D convolution",
             "0.5B 参数\n稀疏卷积在 Mac 上用纯 PyTorch 重写\n与 PyTorch 自带 3D 卷积误差 ~1e-5")),
         (tr("Layout metrics", "布局指标"),
          tr("Official F1 for walls, doors,\nwindows and furniture\nFit verdicts vs human layout (new)\n"
             "Obstacles from boxes / point cloud (new)",
             "官方 F1：墙 / 门 / 窗 / 家具\n摆放判断与人工布局一致率（新增）\n障碍来自家具框 / 点云（新增）")))
    lane(462, 156,
         (tr("11 laser-scanned rooms", "11 个激光扫描房间"),
          tr("Semantic meshes of 10 ScanNet++ rooms\nLaser depth of the ETH3D office\n"
             "→ true length, width, ceiling height",
             "ScanNet++ 10 个房间的语义网格\nETH3D 办公室的激光深度\n量出真实长、宽、层高")),
         (tr("16 photos per room", "整间屋子取 16 张"),
          tr("Evenly spaced along the capture\n(8 and 32 also tested)\nCover the whole room, not one corner",
             "沿拍摄序列均匀取\n（另测 8 张、32 张）\n覆盖整个房间，不只是一角")),
         (tr("Full pipeline", "完整链路"),
          tr("MapAnything-Apache\n→ gravity / Manhattan alignment\n→ SpatialLM layout",
             "MapAnything-Apache\n→ 重力 / 曼哈顿对齐\n→ SpatialLM 布局")),
         (tr("Room size metrics (new)", "房间尺寸指标（新增）"),
          tr("Length / width / ceiling height error (cm)\nPoint cloud measured directly vs layout\n"
             "Overall scale from camera positions\nScale error fed into the fit check (sim.)",
             "长 / 宽 / 层高误差（厘米）\n点云直接量 vs 布局\n相机位置算出的整体尺度\n尺度误差代入摆放判断（模拟）")))
    save(fig, OUT / "eval-setup", theme, preview)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "zh", "both"], default="both",
                    help="en -> docs/figures/, zh -> docs/figures/zh/ (default: both)")
    ap.add_argument("--preview", help="also write PNG previews to PREVIEW/en/ and PREVIEW/zh/")
    a = ap.parse_args()
    for LANG in (["en", "zh"] if a.lang == "both" else [a.lang]):
        OUT = FIGS if LANG == "en" else FIGS / "zh"
        OUT.mkdir(parents=True, exist_ok=True)
        prev = None
        if a.preview:
            prev = Path(a.preview) / LANG
            prev.mkdir(parents=True, exist_ok=True)
        for th in ("light", "dark"):
            architecture(th, prev)
            eval_setup(th, prev)
        print(f"diagrams ({LANG}) ->", OUT)
