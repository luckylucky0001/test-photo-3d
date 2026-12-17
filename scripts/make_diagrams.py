"""Architecture + evaluation-setup diagrams for docs/ (light and dark SVG).

  envs/mapa/bin/python scripts/make_diagrams.py [--preview DIR]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import THEMES, arrow, box, canvas, chip, save, text  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def stage(ax, t, x, y, w, h, kind, title, body, metric=None, dashed=False):
    """A pipeline stage card: coloured kind-chip, title, body lines, optional metric footer."""
    color = {"输入": t["muted"], "模型": t["s"][0], "几何": t["s"][2], "处理": t["s"][2], "输出": t["s"][1],
             "可选": t["muted"]}[kind]
    card = box(ax, t, x, y, w, h, fill=t["bg"], edge=t["border"], lw=1.0, dashed=dashed)
    bar = box(ax, t, x, y, w, 5, fill=color, edge=color, lw=0, r=0, z=3)  # accent strip, clipped to the card
    bar.set_clip_path(card)
    chip(ax, t, x + 12, y + 14, kind, color)
    text(ax, t, x + 14, y + 44, title, size=14, weight="bold")
    text(ax, t, x + 14, y + 68, body, size=11.5, color=t["ink2"])
    if metric:
        ax.plot([x + 14, x + w - 14], [y + h - 34, y + h - 34], color=t["grid"], lw=1, zorder=4)
        text(ax, t, x + 14, y + h - 25, metric, size=11, color=t["ink"])


def architecture(theme, preview):
    t = THEMES[theme]
    W, H = 1280, 660
    fig, ax = canvas(t, W, H)
    text(ax, t, 40, 30, "照片 → 米制房间模型 → 家具放得下吗", size=22, weight="bold")
    text(ax, t, 40, 66, "全部在本机离线运行：Apple Silicon GPU（MPS）或纯 CPU；同一份代码也能跑在 CUDA 服务器上",
         size=13, color=t["ink2"])

    y, h, w, gap, x0 = 112, 176, 212, 40, 40
    xs = [x0 + i * (w + gap) for i in range(5)]
    stage(ax, t, xs[0], y, w, h, "输入", "房间照片 + AR 位姿", "20–30 张，彼此有重叠\nARKit / ARCore 记下内参\n和米制相机位姿，不需要 LiDAR")
    stage(ax, t, xs[1], y, w, h, "模型", "MapAnything-Apache", "照片 + 内参 + AR 位姿\n→ 稠密点云，按 AR 相机\n位置缩放到米；Apache-2.0",
          "GPU ≈ 2.4 s（bf16）· CPU ≈ 14 s")
    stage(ax, t, xs[2], y, w, h, "几何", "重力 / 曼哈顿对齐", "相机朝向定“上”\n墙面法向定房间朝向\n地面归零，单位：米")
    stage(ax, t, xs[3], y, w, h, "模型", "SpatialLM 1.1 · 0.5B", "点云 → 结构化布局\n墙 · 门 · 窗 · 家具框\n权重 CC-BY-NC",
          "GPU ≈ 4–7 s · CPU ≈ 9–12 s")
    stage(ax, t, xs[4], y, w, h, "几何", "摆放检查", "2D 平面图上逐面墙找空位\n障碍①家具框 ②点云占地\n两个意见一致才回答")
    for i in range(4):
        arrow(ax, t, (xs[i] + w + 4, y + h / 2), (xs[i + 1] - 4, y + h / 2))

    # second row: product dimensions in, verdict out, optional photoreal branch
    y2, h2 = 340, 112
    stage(ax, t, xs[3], y2, w, h2, "输入", "商品尺寸 L×W×H", "直接用商品库里的长宽高\n不信图生 3D 的尺寸")
    ym = (y + h + y2) / 2
    ax.plot([xs[3] + w - 40, xs[3] + w - 40, xs[4] + w * 0.25], [y2 - 4, ym, ym], color=t["ink2"], lw=1.5,
            solid_joinstyle="round", zorder=1)
    arrow(ax, t, (xs[4] + w * 0.25, ym), (xs[4] + w * 0.25, y + h + 4))
    stage(ax, t, xs[4], y2, w, h2, "输出", "结论 JSON", "放得下 / 放不下 / 请确认\n靠哪面墙放 · 房间长宽与层高")
    arrow(ax, t, (xs[4] + w * 0.78, y + h + 4), (xs[4] + w * 0.78, y2 - 4))
    stage(ax, t, xs[1], y2, w + gap + w, h2, "可选", "逼真漫游：3D 高斯渲染",
          "WorldMirror / AnySplat 可同时输出高斯；渲染需 NVIDIA GPU（gsplat）\n判断放不放得下用不到这一步", dashed=True)
    arrow(ax, t, (xs[1] + w / 2, y + h + 4), (xs[1] + w / 2, y2 - 4), dashed=True)

    # runtime band
    yb = 492
    box(ax, t, 40, yb, W - 80, 136, fill=t["plane"], edge=t["plane"], lw=0, r=12, z=1)
    text(ax, t, 60, yb + 18, "部署与运行", size=13, weight="bold")
    cols = [
        ("命令行", "deploy/recon.py   照片 → points.ply + cameras.json\ndeploy/layout.py  点云 → 布局 + 摆放检查"),
        ("本机 HTTP 接口（可选）", "deploy/serve.py  只监听 127.0.0.1\n前台运行，Ctrl-C 退出，不开机自启"),
        ("运行时", "PyTorch 2.15 · MPS / CPU / CUDA\n断网可用：HF_HUB_OFFLINE，权重在 ~/.cache/huggingface"),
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
    text(ax, t, 40, 30, "评测怎么做的", size=22, weight="bold")
    text(ax, t, 40, 66, "公开、个人可下载的基准；官方数据划分与指标代码；全程断网（离线模式 + 代理指向关闭端口）",
         size=13, color=t["ink2"])

    def lane(y, h, ds, mid, models, metrics):
        stage(ax, t, 40, y, 270, h, "输入", ds[0], ds[1])
        stage(ax, t, 350, y, 270, h, "处理", mid[0], mid[1])
        stage(ax, t, 660, y, 270, h, "模型", models[0], models[1])
        stage(ax, t, 970, y, 270, h, "输出", metrics[0], metrics[1])
        for x in (310, 620, 930):
            arrow(ax, t, (x + 4, y + h / 2), (x + 36, y + h / 2))

    lane(108, 156,
         ("ETH3D + ScanNet++ v2", "ETH3D：13 个场景，激光扫描真值\nScanNet++：10 个真实房间（测试集）\nMapAnything 官方基准数据"),
         ("多视角采样", "按共视关系抽 8 张 / 4 张\n每场景 5 组，固定随机种子 777\n分辨率 518×336\n对照：同一批照片裁成 85° 视场角"),
         ("9 个重建模型", "MapAnything ×2 · DA3 ×3\nVGGT · Pi3 · WorldMirror · AnySplat\n统一适配到同一接口"),
         ("几何指标", "位姿 AUC@5° / @30°\n点图 / 深度相对误差\n米制尺度误差 · 测距误差（新增）\n延迟 · 峰值内存"))
    lane(292, 140,
         ("SpatialLM-Testset", "107 个室内点云\n（单目视频重建，噪声大）\n+ 人工标注的墙门窗与家具"),
         ("解码方式", "官方随机采样（温度 0.6）\n贪心解码（确定性）\n5 次采样投票"),
         ("SpatialLM 1.1", "0.5B 参数\n稀疏卷积在 Mac 上用纯 PyTorch 重写\n与 PyTorch 自带 3D 卷积误差 ~1e-5"),
         ("布局指标", "官方 F1：墙 / 门 / 窗 / 家具\n摆放判断与人工布局一致率（新增）\n障碍来自家具框 / 点云（新增）"))
    lane(462, 156,
         ("11 个激光扫描房间", "ScanNet++ 10 个房间的语义网格\nETH3D 办公室的激光深度\n量出真实长、宽、层高"),
         ("整间屋子取 16 张", "沿拍摄序列均匀取\n（另测 8 张、32 张）\n覆盖整个房间，不只是一角"),
         ("完整链路", "MapAnything-Apache\n→ 重力 / 曼哈顿对齐\n→ SpatialLM 布局"),
         ("房间尺寸指标（新增）", "长 / 宽 / 层高误差（厘米）\n点云直接量 vs 布局\n相机位置算出的整体尺度\n尺度误差代入摆放判断（模拟）"))
    save(fig, OUT / "eval-setup", theme, preview)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for th in ("light", "dark"):
        architecture(th, a.preview)
        eval_setup(th, a.preview)
    print("diagrams ->", OUT)
