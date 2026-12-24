[English](README.md) | **简体中文**

# 几张照片 → 房间 3D → 家具放不放得下（Apple Silicon 本地离线评测）

在一台 **Apple M6 / 32 GB / macOS 27** 的 Mac 上，把 9 个开源 3D 重建模型（来自 6 个项目）和 SpatialLM 全部装好、**断网**跑标准评测，
并给出能直接用的部署代码：照片 → 米制点云 → 墙/门/窗/家具 → 某件家具靠哪面墙放得下。

**📖 评测文章（图表、架构图、数据分析）：[docs/ARTICLE.zh-CN.md](docs/ARTICLE.zh-CN.md)** · 完整数字：[results/tables.zh-CN.md](results/tables.zh-CN.md)

**🚀 从评测到产品（选型、许可、ARKit / ARCore、App 与服务器集成）：[docs/PRODUCTION.zh-CN.md](docs/PRODUCTION.zh-CN.md)**

**🛋️ 用户离开房间后看到什么（3D 视图、照片效果图、3DGS 与世界模型对比、纯 CPU）：[docs/VISUALIZATION.zh-CN.md](docs/VISUALIZATION.zh-CN.md)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/zh/architecture-dark.svg">
  <img src="docs/figures/zh/architecture.svg" alt="照片 + AR 位姿 → MapAnything-Apache → 重力/曼哈顿对齐 → SpatialLM → 摆放检查" width="100%">
</picture>

## 主要结论

> **更正（2026-12-17）**：第一版说"MapAnything-Apache 量 2 米只差约 4 cm"是评测 bug（模型读到了数据集附带的真值内参、深度和位姿），见 [文章第 5 节](docs/ARTICLE.zh-CN.md#5-在-mac-上跑起来踩过的坑)。以下是修正后的结论。

* **只给照片时，没有模型能在没见过的房间里量准**：ETH3D 室内 8 张照片，三个米制模型直接测距误差 11–16%（DA3-Nested 11%，MapAnything 14%，MapAnything-Apache 16%），量 2 米差 20–30 cm。
* **尺度要从手机来**：`deploy/recon.py --cameras` 接收 ARKit / ARCore 记下的内参和米制相机位姿，并把结果按 AR 相机位置缩放到米。用真值模拟 AR 时，11 个有激光扫描的真实房间（16 张照片）边长误差中位从 14 cm 降到 4 cm、最大从 65 cm 降到 25 cm，层高误差 2 cm。只给 EXIF 焦距不改善量尺寸。DA3-Large 缩放到 AR 相机位置后，在 ETH3D 8 张照片上测得更准（4.0%，MapAnything-Apache 6.8%），但在唯一陌生的整间房上更差，而且**许可有冲突**（Hugging Face 模型卡写 Apache-2.0，官方 GitHub README 写 CC BY-NC 4.0），确认前按不可商用处理（[docs/PRODUCTION.zh-CN.md](docs/PRODUCTION.zh-CN.md)）。
* **固定用 1× 主摄**：DA3 在 124° 超广角上位姿会崩，MapAnything-Apache 反过来在窄视场上估错焦距；固定相机，并让 `recon.py --cameras` 把照片补到模型熟悉的视场角（只传内参不够）。
* **整条链路在 Mac 上离线跑**：8 张照片 Mac GPU 约 7 s（bf16），纯 CPU 约 23 s。只有 3DGS 渲染需要 NVIDIA GPU，判断放不放得下用不到。
* **"放得下吗"不能只信 SpatialLM**：它漏认的家具被当成空地，"其实放不下却说放得下"占 31%。加上点云做第二意见、两者一致才回答，能直接回答 76% 的情况，正确率 90%。
* **SpatialLM 是 CC-BY-NC**：房间尺寸和障碍物都能直接从点云得到，门窗现在改从照片里识别（[docs/FLOORPLAN.zh-CN.md](docs/FLOORPLAN.zh-CN.md)）。

## 整套房子的平面图

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/zh/floorplan-homes-dark.svg">
  <img src="docs/figures/zh/floorplan-homes.svg" alt="从没见过的房子，由照片算出的平面图，叠加真实轮廓" width="100%">
</picture>

**从照片直接得到带墙、门、窗和面积的平面图，不用 SpatialLM，用到的模型和库都可以商用**（本仓库自己的代码还没有许可证文件）。 在 13 套程序从没见过的房子上（2B1B 到 4B3B，共 104 个房间），算出的房间和真实房间的重合度是 **87%**，总面积平均误差 **2.4%**。门窗没有这么可靠（离线识别会漏掉一半的窗），所以 App 要让用户能修改。边拍边算的话，用户拍完最后一张再等 **约 3 秒**（另外 4 套房子各测一次，一台 Apple M6 Mac，离线，不含上传时间）。

户型是真实公寓，但照片是渲染的，手机跟踪漂移是模拟的：真手机、真住宅还没有测过。

```bash
scripts/setup_floorplan.sh
```

```bash
envs/mapa/bin/python deploy/photos_to_plan.py --home examples/home_3b2b --out outputs/example
```

工作原理、结果、速度、拍摄指南和局限：**[docs/FLOORPLAN.zh-CN.md](docs/FLOORPLAN.zh-CN.md)**。

## 用户看到的效果

同一个测量出来的摆放结果，用两种方式展示：在任何浏览器里都能转动的 3D 视图（`viewer/`），以及渲染进用户自己照片里的沙发。沙发放在哪、有多大，都不由生成模型决定。细节以及和 3DGS、世界模型的对比见 [docs/VISUALIZATION.zh-CN.md](docs/VISUALIZATION.zh-CN.md)。

![扫描出的办公室剖切 3D 视图：1.60 m 的示例沙发靠左墙，标出尺寸和前方空地](docs/visuals/3d-dollhouse-zh.jpg)

![左：房间的一张照片，墙边是原来的白沙发。右：同一张照片，换成渲染进去的新沙发](docs/visuals/photo-before-after.jpg)

## 模型与在 Mac 上的状态

| 模型 | 作用 | 权重许可 | 在 Mac 上 |
|---|---|---|---|
| MapAnything / **MapAnything-Apache**（Meta） | 多图 → 相机 + 稠密点云，**米制尺度** | CC-BY-NC / **Apache-2.0** | ✅ 原生 PyTorch，MPS；修了一处 MPS 卡死 |
| Depth Anything 3（字节 Seed）：Giant-1.1 / Nested-Giant-Large-1.1 / **Large-1.1** | 任意视角几何；Nested 有米制尺度 | CC-BY-NC / CC-BY-NC / ⚠️ **有冲突**（模型卡 Apache-2.0，GitHub README CC BY-NC 4.0） | ✅ 去掉 xformers，colmap 导出改为懒加载 |
| VGGT-1B（Meta） | 多图 → 相机 + 深度 | CC-BY-NC（商用版需在 HF 申请） | ✅ |
| **Pi3**（对照） | 多图几何 | **BSD-2** | ✅ |
| HunyuanWorld-Mirror（腾讯） | 多图 → 几何 + 3DGS | 腾讯混元社区许可 | ⚠️ 几何 ✅；3DGS 渲染需 CUDA |
| **AnySplat** | 多图 → 3DGS | **MIT** | ⚠️ 相机/深度 ✅；3DGS 渲染需 CUDA |
| SpatialLM1.1-Qwen-0.5B（群核） | 点云 → 墙/门/窗/家具框 | CC-BY-NC | ✅ 用纯 PyTorch 重写了 `spconv.SubMConv3d`，关闭 flash-attn |

> 个人研究、自测：CC-BY-NC 权重可以用。给客户做商用产品：只用 **粗体** 许可的权重，并自行到官方仓库复核条款。

## 评测数据（个人可直接下载，无需机构申请）

| 评测 | 内容 | 本仓库用了 |
|---|---|---|
| MapAnything 稠密多视角基准（HF `facebook/map-anything-benchmarking`） | ETH3D + ScanNet++ v2，激光扫描真值；位姿 / 点图 / 深度 / 米制尺度 | ETH3D 全部 13 个场景（7 室内 + 6 室外）+ ScanNet++ 测试集最小的 10 个房间 |
| SpatialLM-Testset（HF `manycore-research/SpatialLM-Testset`） | 107 个室内点云 + 人工标注布局 | 全量，官方 `eval.py` |
| 房间尺寸（本仓库新增） | ScanNet++ 带语义的激光网格、ETH3D 办公室激光深度融合 | 11 个真实房间的长、宽、层高 |

在官方指标之外加了**直接测距误差**：不做任何对齐，直接比较"模型量出的两点距离"和真实距离，也就是"拿它量 2 米的墙会差多少"。

## 目录

```
docs/ARTICLE.zh-CN.md         评测文章（英文版 docs/ARTICLE.md）
docs/FLOORPLAN.zh-CN.md       不用 SpatialLM，从照片到整套房子的平面图：方法、结果、速度、拍摄指南
docs/PRODUCTION.zh-CN.md      从评测到产品：选型、许可、手机 AR、App 与服务器集成、serve.py 缺口（英文版 PRODUCTION.md）
docs/VISUALIZATION.zh-CN.md   给用户看结果：3D 视图、照片效果图、3DGS、世界模型、纯 CPU（英文版 VISUALIZATION.md）
docs/visuals/                 VISUALIZATION 用到的截图和效果图
docs/figures/                 文章用图（SVG，浅色 / 深色各一份，跟随 GitHub 主题切换）
deploy/recon.py               照片文件夹（+ 可选 AR 相机）→ points.ply + cameras.json + meta.json（--device mps|cpu|cuda）
deploy/layout.py              点云 → 重力/曼哈顿对齐 → SpatialLM → 房间尺寸 + 家具摆放检查
deploy/fitcheck.py            摆放检查：二维平面图上逐面墙找连续空位；家具框和点云两个意见一致才回答
deploy/photos_to_plan.py      一套房子的照片（按房间分文件夹）→ plan.json + plan.svg（一条命令，也可以当库边拍边算）
deploy/fuse.py                把深度放回手机真实的相机光线上，并让重叠的照片互相一致
deploy/openings.py            门、窗、高家具：照片里的框 → 墙上的位置（Claude 或离线）
deploy/detector.py            离线识别模型（Grounding DINO）
deploy/floorplan.py           点云 → 房间轮廓，墙可以是任意方向（纯几何）
deploy/roomplan.py            单个房间：对齐 + 门窗 + 轮廓
deploy/homeplan.py            房间 → 整套房子：修正漂移、对上两侧的门、生成墙体
deploy/plan_svg.py            画出平面图
deploy/serve.py               可选：本机 HTTP 接口（只绑 127.0.0.1，前台运行，Ctrl-C 退出）
bench/dense_n_view_mps.py     官方稠密多视角基准的 MPS 移植（同数据、同采样、同指标）+ 新增指标与计时
bench/adapters/               WorldMirror、AnySplat 接到同一评测接口
bench/shims/                  spconv / torch_scatter / xformers 的纯 PyTorch 替身
bench/spatiallm_mps.py        SpatialLM 在 Mac 上推理（--greedy 可选贪心解码）
scripts/setup.sh              一键复现环境（锁定上游 commit、打补丁、uv 装依赖）
scripts/download_*.py         下载权重 / 评测数据
scripts/run_*.sh              各项评测（全部断网）
scripts/eval_fit.py           "放得下吗"与人工布局的一致性（随机采样 / 贪心 / 5 次投票）
scripts/eval_fit_occupancy.py 障碍物来自家具框、点云，或两者一致才回答
scripts/field_test.py         用卷尺验证真实房间（模板 docs/field_test_template.csv）
scripts/eval_room_size.py     房间长宽、层高 vs 激光扫描
scripts/eval_room_views.py    8 / 16 / 32 张照片的整体尺度
scripts/make_ar_cameras.py    从基准真值生成 recon.py --cameras 用的 AR 相机文件（模拟手机 AR）
scripts/eval_fit_scale.py     只有尺度误差时摆放判断会不会翻转（模拟）
scripts/make_*.py             文章的图、架构图、完整数据表
viewer/                       可交互 3D 视图（index.html）、照片合成页、示例沙发模型、本地小服务
examples/home_3b2b/           一套 3B2B 的示例，照片是渲染的，用来试 photos_to_plan.py
scripts/setup_floorplan.sh    平面图功能的最小安装（一个环境、两个模型）
scripts/sim_*.py              测试用的房子：挑真实户型（Swiss Dwellings）、用 Blender 渲染照片、生成任务列表
scripts/eval_rooms.py         平面图精度（按房间）；eval_homeplan.py：整套房子；eval_laser_phone.py：真实照片
scripts/detect_local.py       在测试房子上跑离线识别模型
scripts/make_visuals.py       生成 viewer/ 的场景数据（点云、布局、摆放结论和位置）以及合成用的相机
scripts/finish_composites.py  在沙发蒙版内给效果图加模糊和颗粒
patches/                      对上游仓库的三处最小改动
requirements/                 两个 Python 环境的锁定依赖
results/                      全部评测结果（逐组 jsonl、汇总 json、表格）
```

## 复现

```bash
scripts/setup.sh                                      # 建 .tools/uv、envs/mapa (py3.12)、envs/spatiallm (py3.11)
.tools/bin/python scripts/download_weights.py         # ~42 GB → ~/.cache/huggingface
.tools/bin/python scripts/download_benchmark_data.py  # ~88 GB → data/
scripts/run_benchmark.sh "8 4"                        # 主评测，断网（HF_HUB_OFFLINE + 代理指向关闭端口）
scripts/run_followups.sh                              # SpatialLM → 摆放一致性 → 示例 → 房间尺寸 → 速度/精度 → 端到端示例
scripts/run_room_views.sh                             # 8 / 16 / 32 张照片的整体尺度
scripts/run_fov_crop.sh                               # 视场角对照：ScanNet++ 照片裁成 85°
scripts/run_mapa_rerun.sh                             # MapAnything 只给照片重跑（修正版）+ 内参 / 视场角 / 速度对照
scripts/run_mapa_posed.sh                             # MapAnything-Apache + 真值内参和米制位姿（模拟手机 AR）
scripts/run_mapa_16v.sh                               # MapAnything-Apache 16 张照片（ETH3D）
scripts/run_room_ar.sh                                # 11 个房间 + AR 位姿的房间尺寸
scripts/run_camscale.sh                               # 按 AR 相机位置缩放后的测距误差（多个模型）
scripts/run_device_compare.sh                         # Mac GPU 与纯 CPU
envs/spatiallm/bin/python scripts/eval_fit_scale.py   # 尺度误差对摆放判断的影响（模拟，纯 CPU）
envs/mapa/bin/python scripts/make_figures.py          # 文章的数据图
envs/mapa/bin/python scripts/make_diagrams.py         # 架构图、评测流程图
envs/spatiallm/bin/python scripts/make_showcase_figures.py
envs/mapa/bin/python scripts/make_report.py           # results/tables.md
```

32 GB 统一内存下**不要同时跑两个 GPU 任务**，实测会把 swap 吃满。

## 部署用法

```bash
# 1. 照片 + AR 相机 → 米制点云（Apache-2.0 权重，可商用）
envs/mapa/bin/python deploy/recon.py --images ~/Desktop/room_photos --cameras ar_cameras.json --out out/room
#    ar_cameras.json：每张照片的内参 K 和米制相机位姿（ARKit / ARCore 记录），格式见 deploy/recon.py 开头
#    不给 --cameras 也能跑，但只给照片时在没见过的房间里尺度会偏 10–20%（文章 4.1）
#    Mac GPU 上默认 bf16（--precision auto）：精度不变、快 2.7 倍；要和评测数字逐位对照时加 --precision fp32

# 2. 点云 → 房间结构 + 一张 2.0 × 0.9 × 0.85 m 的沙发靠哪面墙放得下
envs/spatiallm/bin/python deploy/layout.py --points out/room/points.ply --cameras out/room/cameras.json \
    --out out/room/layout --fit 2.0x0.9x0.85
#    summary.json 里的 fit_verdict：fits / does_not_fit / please_check（家具框和点云意见不一致时）
#    默认贪心解码，同一组照片永远给同一个答案；--decode sample 是官方随机采样
#    可选 --safety-band 0.05：空位与家具长度只差不到墙长 5% 时也回答 please_check（吸收尺度误差，默认关）

# 没有 GPU 的机器：两步都加 --device cpu（MapAnything 默认开启低内存模式）
envs/mapa/bin/python deploy/recon.py --images ~/Desktop/room_photos --out out/room --device cpu --threads 12

# 可选：本机 API（前台运行，不会开机自启）
envs/mapa/bin/python deploy/serve.py --model mapanything_apache --port 8765
curl -F images=@1.jpg -F images=@2.jpg -F images=@3.jpg http://127.0.0.1:8765/reconstruct -o room.zip
```

## 不会开机自启

本仓库没有任何 launchd plist、登录项、cron 或 `brew services`；所有脚本都在前台运行、跑完即退出。
需要清理时，删除本目录，以及：

* `~/.cache/huggingface/hub/models--*`（模型权重）
* `~/.cache/torch/hub`（DINOv2 初始化权重）
* `~/.local/share/uv/python`、`~/.cache/uv`（uv 下载的 Python 和包缓存）

## 数据与许可

ETH3D 为 CC BY-NC-SA 4.0；SpatialLM-Testset 为 CC BY-NC 4.0；ScanNet++ 只用于计算指标，本仓库不分发它的任何图像或几何。
本仓库暂未附带许可证文件；改写自上游的代码（如 `bench/dense_n_view_mps.py` 源自 MapAnything，Apache-2.0）各按其上游许可。
