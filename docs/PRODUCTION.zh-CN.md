[English](PRODUCTION.md) | **简体中文**

# 从评测到产品：选型、许可、手机 AR 与集成

> 写于 2026-12-17。所有数字都来自本仓库在一台 Apple M6 / 32 GB Mac 上的评测（[ARTICLE.zh-CN.md](ARTICLE.zh-CN.md)）。**手机 AR 数据是用数据集真值模拟的，还没有用真手机实拍测过。**
> 许可于 2026-12-17 对照各项目官方 GitHub README 和 Hugging Face 模型卡核对。本页是工程总结，不是法律意见。

## 摘要

* **默认重建模型：MapAnything-Apache，把手机 AR 的内参和位姿作为输入，再按 AR 相机位置缩放。** 三个候选里，只有它的商用许可没有歧义，也只有它在整间房上验证过：在 11 个激光扫描房间里，墙长误差中位 4 cm。
* **DA3-Giant 在 8 张照片的短组上测得最准（2.5%），但不能商用。** 只当作"能做到多好"的参照，不作为候选。
* **DA3-Large 在这些组上排第二（4.0%），但许可有冲突**：Hugging Face 模型卡写 Apache-2.0，官方 GitHub README 写 CC BY-NC 4.0。它在唯一陌生的整间房上也不如 MapAnything-Apache。在字节书面确认之前，按不可商用处理。
* **SpatialLM（两个版本）都不能商用。** 房间尺寸和障碍物可以直接从点云得到，门窗需要别的来源。
* **没有 AR 时，没有模型能在陌生房间里量准**（误差 11–16%）。让用户报墙高的方案**没测过**，风险见第 5 节。
* **`deploy/serve.py` 只是本机演示，不是产品服务器。** 它不接收 AR 输入，没有布局和摆放检查接口，没有鉴权，也没有任务队列（第 7 节）。

## 1. MapAnything-Apache、DA3-Giant、DA3-Large 对比

| | **MapAnything-Apache** | DA3-Giant-1.1 | DA3-Large-1.1 |
|---|---|---|---|
| 权重许可（官方来源，2026-12-17） | **Apache-2.0**（README 与模型卡一致） | CC BY-NC 4.0（两处一致） | ⚠️ **冲突**：模型卡 Apache-2.0，GitHub README CC BY-NC 4.0 |
| 参数量 | README 未写 | 1.15 B | 0.35 B |
| 自己能给出真实尺度 | ✅，但在陌生房间差 15–16% | ❌ | ❌ |
| 能把 AR 内参和位姿作为输入 | ✅（本仓库在用） | ✅ README 写支持（"pose conditioning"）；**这里没测** | 同 Giant |
| ETH3D 室内，8 张照片，只给照片：位姿 AUC@5 / 形状误差 | 21.2 / 7.6% | **74.9 / 1.6%** | 58.3 / 3.1% |
| 同一批照片，按 AR 相机位置缩放后的测距误差（按 7 个场景算的 95% 置信区间） | 6.8%（4.2–10.1），同时把 AR 当输入 | **2.5%（1.4–4.3）** | 4.0%（2.2–6.2） |
| ETH3D 办公室，绕房间一圈的 16 张照片（唯一对所有模型都陌生的整间房）：布局长 / 宽 / 层高误差 | **+4 / +9 / +7 cm** | 没跑 | −19 / −4 / +27 cm |
| 同一房间：对齐后相机位置与 AR 的差（RMS） | **0.5 cm** | 没跑 | 5.2 cm |
| 11 个激光扫描房间，16 张照片，加 AR：墙长误差中位 | **4.2 cm**（最大 25 cm） | 没跑 | 没跑 |
| ScanNet++ 124° 超广角 → 裁成 85°：位姿 AUC@5 | 78.7 → 6.9 | 18.8 → 74.8 | 6.6 → 51.4 |
| Mac GPU，8 张照片：fp32 / bf16 | 5.4 s / **2.0–2.2 s** | 5.5 s / 不提速 | 4.2 s / 不提速 |
| 内存峰值（fp32） | 10.9 GB | 14.5 GB | 10.8 GB |

DA3 没在那 11 个房间上跑，因为其中 10 个是 124° 拍的 ScanNet++ 房间，所有 DA3 模型在这个视场角上都会崩（第 2 节）。那样比出来的只是视场角，不是房间。

**为什么默认用 MapAnything-Apache：**

1. **许可。** 三个里只有它的官方来源在"可商用"上一致。
2. **在整间房上验证过。** 它在 11 个房间里对照激光扫描检查过，不只是 8 张照片的短组。在唯一陌生的整间房上，长度和层高都比 DA3-Large 准。
3. **用上了手机知道的信息。** 它把 AR 内参和位姿当输入，就不用再猜焦距，而猜焦距正是它最大的弱点（ETH3D 室内加上内参和位姿后 AUC 21 → 96）。它的相机位置和 AR 只差 0.5 cm；DA3-Large 自己估的差 5.2 cm。
4. **速度。** bf16 在 Mac GPU 上快 2.7 倍，精度不变；DA3 用 bf16 没有提速。

**不利于它的证据：** 在 8 张照片的短组上，两个 DA3 都测得更准，而且不是偶然。DA3-Large 在 7 个场景里有 5 个赢过 MapAnything-Apache + AR（差 −2.7 个百分点，95% 置信区间 −5.3 到 −0.5）；DA3-Giant 7 个全赢。所以如果 DA3-Large 的许可确认是 Apache-2.0，就用 `scripts/field_test.py --model da3_large` 在真手机实拍上测一下，并试试 DA3 自带的位姿条件输入，也许能把两边的优势合起来。

## 2. DA3-Giant 误差为什么低，是不是过拟合？

**为什么低：**

* **按 AR 缩放后，剩下的只是形状。** 尺度由 AR 相机位置提供，剩下的误差来自重建的形状和它的相机轨迹是否自洽。DA3-Giant 的形状在 9 个模型里最准（1.6%），位姿也准（AUC@5 74.9），所以对齐到 AR 相机位置后尺度只差 1.8%。
* **模型大。** Giant 和 Large 训练方法相同，Giant 参数是 Large 的 3.3 倍（1.15 B 对 0.35 B）。形状误差 1.6% 对 3.1%，测距误差 2.5% 对 4.0%；7 个场景里 Giant 赢 6 个。
* **训练数据里室内扫描多。** 按 DA3 论文，它的 22 个训练数据集包括 ARKitScenes、ScanNet++（230 个场景）、HyperSim、Aria Digital Twin、Aria Synthetic Environments、ReplicaVMAP 和 SceneNet RGB-D。
* **测试照片对它有利。** ETH3D 的 85° 视场角正好在 DA3 擅长的范围内。

**是不是过拟合？** 数据显示：

* **没有数据泄漏。** DA3 论文只把 ETH3D 用于评测，MapAnything 论文也把它留作测试集。
* **但 ETH3D 是 DA3 自己报告的基准之一。** 作者是看着 ETH3D 的分数做设计和选 checkpoint 的。一个模型可以不在某个基准上训练，却仍在作者报告的基准上显得最好。所以在别的采集方式上测试很重要。
* **领先是一致的，但样本小。** DA3-Giant 在 7 个室内场景里全部赢过 MapAnything-Apache + AR（差 −4.3 个百分点，95% 置信区间 −6.0 到 −2.8）。但这只是 7 个场景 × 5 组，各场景误差从 1.2% 到 7.5% 不等；relief_2 对三个模型都是最难的。
* **评测方式不像真实拍摄。** 每组 8 张照片挤在一个角落里，尺度是在很短的相机基线上估出来的。在唯一一次整间房测试里（办公室，16 张照片），DA3-Large 和 MapAnything-Apache 的排名反过来了。DA3-Giant 没测过整间房。
* **它敏感的是相机，不是场景。** 在 ScanNet++ 的 124° 超广角照片上，DA3-Giant 崩了（AUC@5 18.8），尽管它的训练数据里有 230 个 ScanNet++ 场景。把同样的照片裁成 85°，它回到 74.8。所以它没有"背下" ScanNet++，而是一出训练时见过的视场角范围就不行。手机 1× 主摄约 70°，比 ETH3D 的 85° 还窄，没测过。
* **更明显的过拟合是 MapAnything-Apache。** ScanNet++ v2 是它仅有的 6 个训练数据集之一。它在 ScanNet++ 的 124° 相机上得 78.7，同样的照片裁成 85° 后掉到 6.9，在 ETH3D 上只有 21.2：它学会的是那台相机。给它真实内参能消除大部分问题，这也是要把 AR 内参传进去的又一个理由。

**结论：** DA3-Giant 在短组上的领先是真的，但测的方式不像真实拍摄，而且它本来就不能商用。排名应该用真手机拍的整间房来定（第 8 节）。

## 3. "把 AR 当模型输入"和"事后按相机位置缩放"的区别

`deploy/recon.py --cameras ar_cameras.json` 最多用两种方式使用 AR 数据：

| | **AR 作为模型输入**（只有 MapAnything） | **事后缩放**（任何模型） |
|---|---|---|
| 模型看到什么 | 照片 + 内参 K + 米制相机位姿 | 只有照片 |
| AR 数据纠正了什么 | 焦距（不用再猜视场角）、相机之间的相对位姿、以及大部分尺度 | 只有一个整体尺度、旋转和平移 |
| 模型自己估错位姿带来的误差 | 消除：位姿来自 AR | 保留：会扭曲形状 |
| 是否需要模型支持 | 需要。MapAnything 支持；DA3 写了支持位姿条件输入（这里没测） | 不需要 |
| 对什么敏感 | AR 位姿误差：模型会相信给它的位姿 | 相机分布：照片挨得太近时尺度估计不稳；至少要 3 张、而且不能都在一条线上 |
| 本仓库实测（模拟 AR，ETH3D 室内，8 张照片） | MapAnything-Apache：位姿 AUC@5 21 → 96，形状误差 7.6% → 3.3%，测距误差 16.1% → 7.7% | DA3-Giant 2.5%，DA3-Large 4.0%；MapAnything-Apache 只给照片再缩放 14.5% |
| 整间房（办公室，16 张照片）：相机位置与 AR 的差 | 0.5 cm | DA3-Large 5.2 cm |

* **只当输入还不够。** 即使把米制位姿作为输入，MapAnything-Apache 的深度也没有完全跟上它们的尺度（尺度误差 7.3%）。所以 `recon.py` 对 MapAnything 两步都做：先把 AR 当输入，再用相机中心的相似变换（Umeyama）对齐到 AR 位置，误差从 7.7% 降到 6.8%。其他模型只做第二步。
* **把对齐结果当质量检查。** `meta.json` 记录了 `ar_alignment.scale_applied` 和 `ar_alignment.camera_centre_rms_m`。RMS 大（办公室里 DA3-Large 是 5.2 cm）说明模型的轨迹和手机不一致。拒收一次拍摄的阈值还没标定。
* **手机的深度还没用上。** LiDAR 深度（Pro 款 iPhone 上 ARKit 的 `sceneDepth`）或 ARCore Depth API 可以作为深度输入给 MapAnything。`recon.py` 目前设了 `ignore_depth_inputs=True`；没测过。

## 4. iOS（ARKit）和 Android（ARCore）

本节内容都还没在手机上跑过，来自两个平台的文档；请按你的目标系统版本再核对一遍。

**App 每张照片要记录：** 上传的那张图（原样）、对应这些像素的内参 K、以米为单位的相机到世界位姿、跟踪状态和时间戳。`recon.py --cameras` 接收一个按文件名索引的 JSON：

```json
{
  "IMG_0001.jpg": {
    "K": [[1450.2, 0, 959.1], [0, 1450.2, 718.9], [0, 0, 1]],
    "cam2world": [[r00, r01, r02, tx], [r10, r11, r12, ty], [r20, r21, r22, tz], [0, 0, 0, 1]]
  }
}
```

`cam2world` 用 OpenCV 相机坐标轴：x 向右、y 向下、z 向前。ARKit 的 `ARCamera.transform` 和 ARCore 的 `Camera.getPose()` 都用 OpenGL 风格的相机坐标轴（x 向右、y 向上、朝 −z 看），所以要换算：`cam2world_opencv = cam2world_platform · diag(1, −1, −1, 1)`。

**两个平台共同的坑：**

* **像素和 K 要对应。** 两个平台给出的内参和位姿都对应未旋转的传感器图像（横向），不管手机怎么拿。按这个方向上传图片，K 不要改。如果旋转、裁剪或缩放了图片，K 也要做同样的变换。`recon.py --cameras` 按存储的像素读图，忽略 EXIF 方向标记（只给照片的路径会应用它），所以不要依赖 EXIF 旋转。
* **一次连续的会话。** 只在跟踪正常时拍（ARKit `trackingState == .normal`，ARCore `TrackingState.TRACKING`）。如果跟踪丢失或重新定位，世界原点可能跳变：重新开始拍。
* **走着拍，不要原地转。** 原地转身没有相机基线，而 AR 尺度和缩放这一步都依赖它。沿着墙走；20–30 张，相邻照片重叠一半（见文章 6.3）。
* **相机视频流就够用。** 模型用的是 518 像素宽的图，AR 相机帧完全够。更高分辨率的照片只在展示照片或把家具合成进去时有用。
* **AR 漂移是真实存在的，这里没测过。** 它会直接加到墙长误差上。用卷尺量出来（第 8 节）。

**iOS（ARKit）：**

* `ARCamera.intrinsics` 对应 `ARCamera.imageResolution`，也就是 `ARFrame.capturedImage` 的尺寸（传感器方向的 YCbCr 图像）。
* `ARSession.captureHighResolutionFrame`（iOS 16 及以上）返回一帧更高分辨率的图像，并带有它自己的相机参数，要用这一帧的内参配这张图。
* 世界跟踪用的是 1× 广角主摄，正好符合"固定用 1× 主摄"的建议。
* 在带 LiDAR 的设备上，Apple RoomPlan 能直接给出带尺寸的墙、门、窗。它不开源，但可以替代 SpatialLM 识别门窗（第 6 节）。

**Android（ARCore）：**

* 用 `Camera.getImageIntrinsics()` 配 CPU 图像（`Frame.acquireCameraImage()`），不要用 `getTextureIntrinsics()`，那个对应 GPU 纹理。两者都是未旋转的。
* 用 `Camera.getPose()`（物理相机，曝光中心时刻），不要用 `getDisplayOrientedPose()`，那个为了屏幕显示旋转过 90° 的整数倍。
* CPU 图像默认分辨率较小；通过 `Session.setCameraConfig` 选一个 CPU 图像更大的 `CameraConfig`。
* ARCore 只在认证设备上运行，需要 Google Play Services for AR：设备出厂时带 Play 商店，并运行 Android 7.0 或更高版本（或 Google 设备列表上写的版本）。没有 Google Play 的手机需要别的方案，例如华为 AR Engine（这里没覆盖）。

## 5. 不用 AR：让用户报墙高（没测过）

思路：用户输入层高，把重建结果按地面到天花板的距离缩放到这个值。这样任何手机、从任何地方上传的照片都能用。**这个方案没测过。** 风险：

1. **层高误差直接变成尺度误差。** 2.6 m 的层高报错 10 cm 就是 3.8%，4 m 的墙会差 15 cm，是摆放检查两端各留 5 cm 余量的三倍。很多人只大概知道自家层高。
2. **天花板必须拍到并重建出来。** 用户会拍家具和地面；天花板没有纹理，常常只拍到一部分。本仓库自己的真值就踩过这个坑：天花板扫描不全时，估出的竖直方向最多偏了 16°（文章 4.6）。
3. **一个数只能修尺度，修不了形状。** 没有 AR 位姿时，MapAnything-Apache 在陌生房间的形状误差是 7.6%（DA3-Large 3.1%）。层高再准也修不掉。
4. **校准的是错误的方向。** 层高修的是竖直方向，摆放检查要的却是水平长度。估错焦距的模型会不均匀地拉伸深度（MapAnything-Apache 在窄视场上就会这样，见第 2 节），所以水平长度可能仍然不对。
5. **没有统一层高的房间：** 斜顶阁楼、横梁、吊顶局部降低、跃层。这时"墙高"本身就有歧义。
6. **输入错误：** 厘米和米、英尺混用，把层间高度当成净高。

如果一定要用：

* 改为让用户报一个**水平**长度：用卷尺量一面墙，或者报一个门宽。
* 把 EXIF 焦距作为内参传进去，让模型不用猜。
* 把重建出的尺寸展示给用户确认；空位比所需长度多不到 5% 时回答"请确认"。
* 正式依赖之前，先在 11 个激光扫描房间上模拟（把只给照片的重建按真实层高 ± 5 / 10 cm 缩放），再用真手机测。[文章 6.1 的表](ARTICLE.zh-CN.md#61-推荐链路)把"量一个已知长度"列为没有 AR 时的退路，这个也还没测过。

## 6. 许可：哪些能商用，有哪些风险

**按组件**（官方来源，2026-12-17 核对）：

| 组件 | 许可 | 能否商用 |
|---|---|---|
| MapAnything-Apache | Apache-2.0 | ✅（见下面的训练数据风险） |
| MapAnything | CC-BY-NC 4.0 | ❌ |
| DA3-Giant-1.1、DA3-Nested-Giant-Large-1.1 | CC BY-NC 4.0 | ❌ |
| **DA3-Large-1.1**（本仓库测的版本） | ⚠️ 模型卡：Apache-2.0。GitHub README：CC BY-NC 4.0。旧版 DA3-Large 两处都是 CC BY-NC 4.0 | **书面确认前按 ❌ 处理** |
| DA3-Base、DA3-Small、DA3Metric-Large、DA3Mono-Large | GitHub README 写 Apache 2.0 | 纸面上 ✅；**这里没测**（Metric 和 Mono 是单张图模型） |
| VGGT-1B | CC-BY-NC | ❌。另有一个商用版权重，这里没测 |
| Pi3 | BSD-2-Clause | ✅。只测了只给照片的情况（AUC@5 46.7，形状 3.5%），没测 AR 缩放 |
| AnySplat | MIT | ✅，但几何是 9 个模型里最弱的 |
| HunyuanWorld-Mirror | 腾讯混元社区许可 | 有条件：请阅读条款 |
| SpatialLM 1.1 | 权重 CC-BY-NC 4.0（Sonata 编码器）；代码 Apache-2.0 | ❌ |
| SpatialLM 1.0（Llama-1B、Qwen-0.5B） | 基于 SceneScript 编码器，CC-BY-NC 4.0 | ❌ |
| three.js（3D 视图） | MIT | ✅ |
| ETH3D、ScanNet++ | 研究 / 非商用条款 | 只能用于评测和本仓库的演示，不能进产品 |
| 本仓库 | 还没有 LICENSE 文件；打过补丁的上游代码沿用上游许可 | 复用前先定 |

**目前纸面上可以商用的组合：**

手机 AR 拍摄 → MapAnything-Apache（AR 作为输入并缩放）→ 从点云得到房间尺寸和障碍物 → 门窗由用户提供（在照片上点一下）、或用带 LiDAR 的 iPhone 上的 Apple RoomPlan、或用取得授权的 SpatialLM → `deploy/fitcheck.py` → 3D 视图和照片效果图（本仓库代码、three.js）。

去掉 SpatialLM 的代价：摆放检查少了第二个意见。只用点云时，"其实放不下却说放得下"降到 10%，但"其实放得下却说放不下"升到 28%（文章 4.8），所以"请确认"的回答会变多。

**风险：**

1. **DA3-Large 的许可冲突。** 两个官方来源说法不一，只涉及 -1.1 版本（旧版两处都是 CC BY-NC）。上线前请字节 Seed 的 Depth Anything 3 团队给出书面答复。
2. **训练数据是灰色地带。** Apache-2.0 的权重，训练时仍然用了只许研究使用的数据集。
   * MapAnything-Apache 的 6 个训练数据集里有 ScanNet++ v2，它自己的许可是非商用的。MapAnything 论文注明，ScanNet++ 的条款允许用它训练模型并以宽松许可发布。
   * DA3 的模型卡写"仅使用公开学术数据集"；它的 22 个训练数据集里也有 ScanNet++。
   * 用这类数据训练出来的权重能否商用，目前没有定论。请做法务审查，并留存当时依据的模型、版本和许可原文。
3. **许可会变。** DA3 已经用 -1.1 版本替换了原来的权重，模型卡和 README 也会改。请固定 Hugging Face 的具体 revision，并在采用模型当天保存许可原文。`scripts/setup.sh` 固定了上游代码的 commit，但没有固定权重的 revision。
4. **不可商用的模型只差一个参数。** `recon.py --model` 接受这里测过的所有模型，`deploy/layout.py` 默认用 SpatialLM。生产环境里请给模型设白名单，并检查 `recon.py` 写进 `meta.json` 的 `weights_license`。

## 7. App 与服务器的集成，以及 `serve.py` 还缺什么

**建议的流程：**

1. **App：** 在 AR 会话里用 1× 主摄拍 20–30 张，沿房间走一圈。打包图片、`ar_cameras.json`（第 4 节）和设备型号。
2. **上传**：HTTPS 加鉴权。服务器保存数据包并排入任务队列；App 立刻拿到一个 `room_id`。
3. **Worker**（GPU 机器或 Mac；每个任务约占 10 GB 内存）：`recon.py`（MapAnything-Apache + AR）→ 房间尺寸、障碍物，有授权时再加门窗 → 一个 3D 视图可直接加载的场景文件。
   这台 Mac 上的耗时：8 张照片 GPU（bf16）约 7 s，26 张约 17 s，纯 CPU 8 张约 23 s；加载模型约 11 s，所以 worker 要常驻。
4. **App** 轮询，或在房间就绪时收到推送。
5. **商品页：** `check_fit(room_id, L, W, H)` 在已保存的房间上运行 `fitcheck`。它不用模型、只用 CPU，所以每个商品都能回答，不需要重新重建。
6. **展示：** 网页视图加载 3D 视图（`viewer/`），配上商品自己的 3D 模型，按标注尺寸缩放（见 [VISUALIZATION.zh-CN.md](VISUALIZATION.zh-CN.md)）。
7. **Agent：** 把这些步骤包装成工具，例如 `create_room`、`get_room`、`check_fit`、`get_view_url`，agent 就不需要在自己的沙箱里跑模型。

**`deploy/serve.py` 现在能做的：** `GET /health`，以及 `POST /reconstruct`：接收 1–64 张图，返回一个包含 `points.ply`、`cameras.json` 和 `meta.json` 的 zip。它只监听 127.0.0.1，前台运行，每次请求后删除上传文件，并在请求之间释放 GPU 内存。它做过一次冒烟测试（ETH3D 办公室，5.3 s 返回 HTTP 200）。

**还缺的：**

| 优先级 | 缺口 | 为什么重要 |
|---|---|---|
| 必须 | **AR 输入。** `/reconstruct` 只收图片，从不传 `--cameras` | 没有 AR，陌生房间的结果差 11–16%（第 1 节） |
| 必须 | **布局和摆放检查接口** | 它们跑在第二个 Python 环境（`envs/spatiallm`）里，需要自己的 worker 或服务 |
| 必须 | **异步任务和队列** | 一次请求阻塞 7–30 s。处理函数是 `async def`，却直接运行模型，堵住了事件循环，所以任务进行中 `/health` 也没有响应。并发请求会抢同一块 GPU，每个约 10 GB |
| 必须 | **鉴权、TLS 和公网入口** | 它故意只监听 127.0.0.1；应该放在网关后面，而不是直接开放端口 |
| 必须 | **上传限制和校验** | 最多 64 张图，但没有限制每张图的字节数和像素数（解压炸弹） |
| 必须 | **隐私** | 家里的照片是个人数据：用户同意、保存期限、按要求删除、访问日志 |
| 应该 | **3D 视图可直接用的输出** | `scripts/make_visuals.py` 是离线生成 3D 视图数据的，而且只针对办公室演示 |
| 应该 | **在返回结果里带质量指标** | 返回 `camera_centre_rms_m`、照片数量和跟踪警告；对质量差的拍摄拒收或打标记 |
| 应该 | **版本信息** | 每个结果都带上模型、权重 revision、许可和流水线版本 |
| 应该 | **NVIDIA 支持** | `serve.py` 只会选 Mac GPU 或 CPU。`recon.py --device cuda` 存在，但从没在 NVIDIA GPU 上跑过 |
| 应该 | **错误处理、超时、日志和监控指标** | 现在出错只会返回一个光秃秃的 HTTP 500 |
| 应该 | **打包和测试** | 没有容器镜像或 Linux 安装脚本；`scripts/setup.sh` 面向 macOS。没有自动化测试 |

## 8. 下一步要测的

1. **真手机：** 3–5 个住宅，ARKit 和 ARCore 都测，用卷尺量（[field_test_template.csv](field_test_template.csv)、`scripts/field_test.py`）。只有这样才能测出 AR 漂移和手机照片质量的影响，并在 MapAnything-Apache 和 DA3 之间做最终选择。
2. **DA3 自带的位姿条件输入**，以及 Apache 许可的 DA3-Base / DA3-Small，用同样的评测方式。
3. **墙高方案的模拟**，在 11 个激光扫描房间上做（第 5 节）。
4. **DA3-Large 许可的书面答复。**
5. 上表中标为"必须"的 **`serve.py` 缺口**。
