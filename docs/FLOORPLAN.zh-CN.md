[English](FLOORPLAN.md) | **简体中文**

# 不用 SpatialLM，从照片直接得到平面图

用手机在同一次 AR 会话里逐个房间拍照，就能得到整套房子的平面图：房间轮廓和每面墙的长度、门、窗、面积，以及哪扇门连着哪两个房间。测试覆盖从开间到 5B3B 的户型，包括 L 形房间、斜墙和开放式客餐厅。**每个部件的许可都允许商用。**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/zh/floorplan-pipeline-dark.svg">
  <img src="figures/zh/floorplan-pipeline.svg" alt="流程：照片和 AR 位姿、MapAnything-Apache 深度、门窗识别、对齐、几何算法求轮廓、拼成整套房子" width="100%">
</picture>

## 结论

@@SUMMARY@@

**还没有验证的：** 真手机、真实住宅。整套房子的数字来自真实公寓的户型，但照片是*渲染*的，跟踪漂移是*模拟*的。真实照片只逐个房间测过。见[局限](#局限)。

## 试一下

```bash
scripts/setup_floorplan.sh          # 一个环境加两个模型，约 6 GB；不需要 sudo，不设置任何开机启动
```

```bash
envs/mapa/bin/python deploy/photos_to_plan.py --home examples/home_3b2b --out outputs/example
```

程序会写出 `plan.json`（房间、墙、门、窗、面积，单位是米）和 `plan.svg`（图纸）。示例是一套 3B2B，照片是渲染的。默认用 `--recognize offline`，不向互联网发送任何内容。`--recognize claude` 改用 Claude Haiku 5.5，门窗识别得更好，但会把照片发给 Claude API，需要先运行 `ant auth login` 或设置 API key。

## 工作原理

1. **深度。** 用户还在拍的时候，MapAnything-Apache 就每 4 张照片算一次深度。
2. **对齐。** 用手机自己的镜头参数和 AR 位姿，把每个深度像素放回真实的光线上。重叠的照片互相校正比例和位置，AR 会话给出的地面高度用来确定尺度。
3. **识别。** 视觉模型在照片里框出门、窗和高家具。把框和量出来的墙面求交，就得到门窗的位置和宽度（米）。标出高家具，是为了不把衣柜当成墙。
4. **轮廓。** 从上往下看，程序用最小割把"室内"和"室外"分开：沿着看到的墙走，补上被家具挡住的缺口，并且尽量少用拐角。墙可以是任意方向。这一步是 CPU 上的纯几何计算，没有训练出来的模型，也就没有额外的许可问题。
5. **整套房子。** 在 AR 坐标系里把房间拼起来。相邻房间之间的漂移，用两边都看到的门和墙厚来修正。如果两个房间都占了同一块地方，就归在那里拍过照的房间；两个房间之间有很宽的开口时，沿着中间的墙线把它们分开。
6. **标出没把握的地方。** 证据不足的门窗（例如只在两张照片里出现过），在 `plan.json` 里标为 `"confirm": true`，图上画成虚线，App 只需要就这几处问用户。
7. **一处失败不影响全局。** 量不出来的房间会被单独拿掉，连同原因列在 `missing_rooms` 里，App 可以请用户输入它的尺寸；房子的其余部分照常给出。

### 最关键的一处修正

MapAnything-Apache 可以输入相机内参，但对 67° 的照片（手机 1× 主摄）它并不理会：它按 87° 镜头预测光线，深度短了 20–30%，每个房间都会变形。**给照片加一圈灰边、把视角撑到约 87°，问题就解决了**：预测的焦距和真值相差不到 1%，深度误差降到百分之几。`deploy/recon.py --cameras` 会自动加灰边。本仓库以前写过"把内参传进去就够了"，那是错的，这里更正。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/zh/floorplan-real-photos-dark.svg">
  <img src="figures/zh/floorplan-real-photos.svg" alt="10 个有激光扫描的真实房间，真实照片：每一步之后的精度" width="100%">
</picture>

## 整套房子的结果

@@HOMES@@

## 真实数据上的结果

**真实照片，激光扫描真值**（上图）。ScanNet++ 的 10 个房间，每间 20 张照片，裁到手机的 67° 视角：房间重合度 0.94，墙的位置误差中位 4.5 cm，面积误差 3.5%，层高误差 4 cm。有两点要注意：位姿是数据集自带的，没有手机漂移；MapAnything 的训练数据里有同一数据集的其他房间，所以陌生的房子会差一些。

**真实公寓，建筑级参考模型。** 两套公寓共 18 个房间，用 HoloLens 2 扫描，并有 BIM 模型。它们是点云，所以只检验第 4、5 步，不涉及照片：房间重合度 0.95，墙的位置误差中位 2.0 cm，面积误差 1–2%。也就是说，点云干净时，几何这一步不是瓶颈，瓶颈是从照片得到的深度。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/zh/floorplan-apartments-dark.svg">
  <img src="figures/zh/floorplan-apartments.svg" alt="两套真实公寓：算出的平面图和 BIM 参考" width="100%">
</picture>

## 门窗识别该用哪个模型？

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/zh/floorplan-recognition-dark.svg">
  <img src="figures/zh/floorplan-recognition.svg" alt="离线模型与 Claude Haiku、Sonnet、Opus 的房间轮廓、门、窗精度和费用" width="100%">
</picture>

* **Claude Haiku 5.5 性价比最高**：每套房子约 0.02 美元，和 Sonnet 5.6、Opus 5.6 相差不到 4 个点，而后两者贵 20–35 倍。每张照片单独发一个请求、并行发送，也是最快的方式，约 4 秒。
* **离线用 Grounding DINO 也能用，而且免费**，但漏掉的门更多，误报也更多。用 416 px 的输入，速度是默认尺寸的两倍，精度一样。
* **房间轮廓几乎不受这个选择影响。** 完全不做识别，在这些房间上低 2 个点，在没见过的房子上没有变差。

以上是 33 个开发房间的结果。Haiku 没有在留出的房子上跑过，所以它在那里的优势是预期，不是实测。

## 速度

@@SPEED@@

## 怎么拍

拍法和模型一样重要，而且 App 可以引导用户：

* **整套房子用一次 AR 会话**，加一个"下一个房间"按钮。换房间时不要重新开始会话。
* **普通房间：手机横着拿，拍 10–20 张**，背对一面墙、沿着墙走，每个墙角都要拍到。
* **小卫生间和储物间（约 6 m² 以下）：手机竖着拿，交替对准墙脚线和天花板边。**在 13 个这样的房间上，重合度从 0.71 升到 0.90，面积误差从 44% 降到 8%。大房间用这种拍法反而更差（0.87 对 0.92），因为每张照片拍到的墙更少。
* **1–1.5 m² 的储物间：让用户直接输入尺寸。** 手机离每面墙只有半米，照片里几乎只有白墙。测试中，1.1 m² 以下的小间程序都能发现并说明；1.1–1.5 m² 的小间面积偏差 30–45%，而且没有提示。
* **每扇门正对着拍一张。** 只从很斜的角度看到的门最容易漏掉。
* **只用 1× 主摄**，关掉超广角。

## 不用 AR 行不行

只有照片和焦距不够。33 个房间、渲染照片的结果：

| 用户提供什么 | 面积误差在 5% 以内的房间 | 误差超过 15% 的房间 |
|---|---|---|
| 只有照片 | 33 间里 3 间 | 33 间里 15 间 |
| 照片 + 准确的层高 | 33 间里 14 间 | 33 间里 10 间 |

而且每个房间各有各的坐标系，没法拼成整套房子。所以 AR 仍然是必需的。

## 和 SpatialLM 比

在 SpatialLM 自己的测试集上（从视频得到的裸点云，77 个房间），轮廓仍然是 SpatialLM 更好：房间重合度 0.80 对 0.76，面积误差中位 8.6% 对 14.6%。那份数据既没有照片，也没有相机位置，而本方法依赖这些。选本方法的理由是许可：SpatialLM 的权重是 CC-BY-NC，不能商用。

## 许可

| 部件 | 许可 | 说明 |
|---|---|---|
| MapAnything-Apache（代码和权重） | Apache-2.0 | 训练数据里有研究用数据集，见 [PRODUCTION.zh-CN.md 第 6 节](PRODUCTION.zh-CN.md#6-许可哪些能商用有哪些风险) |
| DINOv2（骨干网络代码） | Apache-2.0 | |
| Grounding DINO base | Apache-2.0 | 离线识别 |
| Claude API | 商业条款 | 可选；用户家里的照片会离开你的服务器，隐私说明里要写清楚 |
| 轮廓、对齐和拼接（`deploy/`） | 本仓库 | NumPy、SciPy、Shapely、OpenCV |

以上是技术角度的整理，不是法律意见。

**数据来源。** 户型：Swiss Dwellings v3.0.0，Archilyse AG，[doi.org/10.5281/zenodo.7788422](https://doi.org/10.5281/zenodo.7788422)，CC BY 4.0（合并了中间没有墙的房间，加了家具并渲染）。真实公寓：HoloLens 2 公寓数据集，[doi.org/10.5281/zenodo.24345251](https://doi.org/10.5281/zenodo.24345251)，CC BY 4.0。家具、贴图和光照：[Poly Haven](https://polyhaven.com)，CC0。ScanNet++ 只用于本地评测，仓库里没有它的任何图片或几何数据。

## 局限

* **没有用过真手机。** 跟踪漂移是模拟的：约为行走距离的 1%，外加缓慢的转向。在 4 居室里，这会让房间错开 10–40 cm，是那里最主要的误差。真实的 iPhone 或 Android 手机漂移多少，需要实测。
* **渲染的照片比真实照片干净**：没有运动模糊，没有镜子，地上没有杂物，卫生间的墙也很素。真实住宅会有这里看不到的错误。
* **地面高度是模拟的**，误差 1.5 cm，假设 AR 会话在每个房间都检测到了地面。模拟的跟踪尺度误差（约 1%）没有算进去。
* **非常小的房间会失败。** 见上面的拍摄说明。
* **只有瑞士公寓。** 多层住宅、斜屋顶、弧形墙和错层都没有测过。每一层要单独开一次会话。
* **离线时，门是最弱的一环。** App 里要让用户确认虚线的门，并且能增删门。
* **离线时，伸进房间的隔墙不可靠。** 在 16 套见过的房子里，画出的 24 道隔墙只有 14 道是真的，其余是家具的侧面。
* **外墙一律画成 30 cm 厚。** 从室内拍的照片量不出外墙厚度。
* **所有参数都是在同一个数据集的房子上调的**，留出的房子来自其他楼栋。

## 复现

```bash
envs/plan/bin/python -I scripts/sim_plans.py                                                            # 选户型（需要把 Swiss Dwellings 放在 data/）
envs/plan/bin/python -I scripts/sim_plans.py --final && envs/plan/bin/python -I scripts/sim_plans.py --check   # 第二、第三批留出的房子
envs/blender/bin/python scripts/sim_render.py --small-upright 6                                         # 渲染照片
envs/mapa/bin/python scripts/recon_batch.py --jobs <jobs.json>                                          # 重建（任务列表由 scripts/sim_jobs.py 生成）
envs/detect/bin/python scripts/detect_local.py --split check                                            # 离线识别门窗
envs/plan/bin/python scripts/eval_homeplan.py --split check --detector gdino_s416                       # 给整套房子打分
envs/plan/bin/python scripts/make_floorplan_figures.py                                                  # 图表
```

结果的 JSON 在 [`results/floorplan/`](../results/floorplan)。上面的模型对比共花费 Claude API 10.18 美元。
