**English** | [简体中文](ARTICLE.zh-CN.md)

# Does the sofa fit, judged from a few phone photos? A local, offline Mac benchmark of open-source 3D reconstruction models

> Tested 2026-12-17 · Apple M6 (2 super cores + 4 performance cores + 6 efficiency cores) / 32 GB unified memory / macOS 27.2 · PyTorch 2.15 (MPS) · fully offline throughout
> The code, raw results and reproduction scripts are all in this repo; every number can be regenerated with [`scripts/`](../scripts).

## TL;DR

> **Correction (2026-12-17)**: the first version of this write-up said "MapAnything-Apache is only about 4 cm off on a 2 m measurement, far ahead of the rest". That was a benchmark bug: the model was reading the ground-truth intrinsics, depth and camera poses that ship with the dataset (first row of Section 5). The conclusions below are the corrected ones.

1. **With photos alone, not a single model measures accurately in a room it has never seen.** On 8 ETH3D indoor photos, the measuring errors of the three models that output metric scale are: DA3-Nested 11% (non-commercial), MapAnything 14% (non-commercial), MapAnything-Apache 16%, i.e. a 2 m measurement is 20–30 cm off; even with 16 photos, MapAnything-Apache only gets down to 14.8%. On ScanNet++, which comes from the same source as its training data, MapAnything-Apache reaches 3.6%, so it is accurate on "the kind of room it has seen" and not once the environment changes.
2. **Scale has to come from the phone.** Take the photos inside an ARKit / ARCore session, record each photo's intrinsics and metric camera pose, pass them to the reconstruction model, and then scale the whole result to the AR camera positions (`deploy/recon.py --cameras`). With AR simulated from ground truth, the measuring errors on 8 ETH3D photos are: DA3-Giant 2.5% (non-commercial), DA3-Large 4.0% (license disputed, see [PRODUCTION.md](PRODUCTION.md#6-licenses-what-can-be-used-commercially-and-the-risks)), MapAnything-Apache 6.8% (Apache-2.0). Giving only the EXIF focal length does not help with measuring sizes (end of 4.1).
3. **Shooting the whole room (16 photos) and adding AR poses gives a median room length/width error of 4 cm, a maximum of 25 cm, and 2 cm on ceiling height** (11 real rooms with laser scans). With photos only it is a median of 14 cm and a maximum of 65 cm, and 10 of these 11 rooms come from the same source as MapAnything's training data, so these numbers are optimistic. The AR poses are simulated from ground truth; a real phone adds another 1–2% of drift.
4. **The whole pipeline runs offline on a Mac**: 8 photos take about 7 s on the Mac GPU (bf16, same accuracy) and about 23 s on CPU only, with no NVIDIA graphics card needed. Only photorealistic 3DGS rendering cannot do without CUDA, and deciding whether something fits does not use it.
5. **SpatialLM turns a point cloud into walls, doors, windows and furniture boxes, but it is CC-BY-NC and cannot be used commercially as is.** Beds and sofas are recognized very well (97%, 79%); walls, doors and windows score 6–15 points below the officially reported values; the investigation is in 4.7.
6. **Don't trust SpatialLM alone for "does it fit".** Furniture it misses is treated as empty floor, so "says it fits when it actually does not" is as high as 31%. Using the point cloud itself as a second opinion and answering only when the two agree, 76% of cases get a direct answer, with 90% accuracy; the rest prompt the user to check.
7. **Always use the 1× main camera, and widen its photos with a gray border before MapAnything-Apache sees them** (updated 2026-12-24: passing the focal length alone is not enough, see [FLOORPLAN.md](FLOORPLAN.md#the-one-fix-that-mattered-most)). Field of view affects different models in opposite directions: DA3's pose AUC@5 on the 124° ultra-wide is only 7–20, and cropping to 85° brings it back to 51–78; MapAnything-Apache is the exact opposite, dropping from 79 to 7 after cropping to 85°, because it gets the focal length wrong.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/architecture-dark.svg">
  <img src="figures/architecture.svg" alt="Architecture: photos → MapAnything-Apache metric point cloud → gravity/Manhattan alignment → SpatialLM layout → fit check → verdict" width="100%">
</picture>

---

## 1. The problem

The e-commerce scenario: a user takes a few photos of their own room, and the system decides "will this sofa / bed / wardrobe fit, and against which wall". The furniture side already has 3D models and product dimensions; what is missing is the room side.

In this task **what matters most is real-world scale (meters)**; how good it looks is secondary:

1. **Photos → point cloud with real-world scale**. Only models that output metric scale can "measure" directly; a model that only gives relative scale, however accurate its shape, still needs a known length as a reference.
2. **Point cloud → structured room** (walls, doors, windows, existing furniture). Comparing furniture directly against a point cloud is very unreliable; once the room is turned into "wall lines + door openings + furniture boxes", whether something fits becomes a 2D geometry problem.
3. **Fit check**. Furniture dimensions come straight from the length, width and height in the product catalog, not from the dimensions of an image-to-3D model (those are generated and inaccurate).

A photorealistic 3D Gaussian (3DGS) walkthrough is an optional fourth step. **Deciding whether something fits does not need it**, and it happens to be the only step that cannot do without an NVIDIA GPU (rendering depends on gsplat, which needs CUDA). This also explains why "Real to Sim"-style demos "can't get the particles running" in a sandbox without a GPU. How to show the result to a customer without 3DGS, and where world models fit in: [VISUALIZATION.md](VISUALIZATION.md).

## 2. Models under test

| Model | Maker | Output | Metric scale | Weight license | Commercial use | On the Mac |
|---|---|---|---|---|---|---|
| **MapAnything-Apache** | Meta | Cameras + dense point cloud | ✅ | Apache-2.0 | ✅ | ✅ Native |
| MapAnything | Meta | Same as above | ✅ | CC-BY-NC 4.0 | ❌ | ✅ Native |
| Depth Anything 3 Nested-Giant-Large-1.1 | ByteDance Seed | Cameras + depth | ✅ | CC-BY-NC 4.0 | ❌ | ✅ |
| Depth Anything 3 Giant-1.1 | ByteDance Seed | Cameras + depth | ❌ | CC-BY-NC 4.0 | ❌ | ✅ |
| Depth Anything 3 Large-1.1 | ByteDance Seed | Cameras + depth | ❌ | ⚠️ Disputed: model card Apache-2.0, GitHub README CC BY-NC 4.0 | ⚠️ Not until confirmed | ✅ |
| VGGT-1B | Meta | Cameras + depth | ❌ | CC-BY-NC (a separate commercial version is available on application) | ❌ | ✅ |
| Pi3 (reference) | — | Cameras + pointmap | ❌ | BSD-2 | ✅ | ✅ |
| HunyuanWorld-Mirror | Tencent Hunyuan | Cameras + depth + 3DGS | ❌ | Tencent Hunyuan Community License | Conditional | ⚠️ Geometry ✅, 3DGS rendering needs CUDA |
| AnySplat | — | Cameras + depth + 3DGS | ❌ | MIT | ✅ | ⚠️ Geometry ✅, 3DGS rendering needs CUDA |
| **SpatialLM1.1-Qwen-0.5B** | Manycore | Point cloud → walls/doors/windows + furniture boxes | — | CC-BY-NC 4.0 | ❌ | ✅ Sparse convolution rewritten in pure PyTorch |

The official repositories are authoritative on licensing; re-check them yourself before commercial use. Using the CC-BY-NC weights for personal research and self-testing is fine.

## 3. Evaluation method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/eval-setup-dark.svg">
  <img src="figures/eval-setup.svg" alt="Evaluation setup" width="100%">
</picture>

**Data (individuals can download it directly, no institutional application needed)**

* **MapAnything dense multi-view benchmark** (HF `facebook/map-anything-benchmarking`, Apache-2.0): all 13 ETH3D scenes (laser-scan ground truth), and the 10 smallest real rooms in the ScanNet++ v2 test set (laser-scan ground truth; the ScanNet++ part is still bound by its original non-commercial research terms, so this repo contains no ScanNet++ images or renders). For each scene, 5 photo sets (8 / 4 photos) are drawn by covisibility, with a fixed random seed of 777 and a resolution of 518×336, matching the official benchmark.
* **SpatialLM-Testset** (HF, CC-BY-NC 4.0): 107 indoor point clouds reconstructed from monocular video + human-annotated layouts, scored with the official `eval.py`.

**Metrics**: the official pose AUC@5°/@30°, pointmap and depth relative errors, ray direction error and metric scale error; plus two new metrics directly related to "measuring sizes":

* **Direct measuring error**: with no alignment of any kind, randomly pick pairs of points whose ground-truth distance is > 0.5 m, compare "the distance the model measures" with the true distance, and take the median relative error. In other words, "how far off a 2 m wall would be if you measured it with this model". Only meaningful for metric-scale models.
* **Shape error**: same as above, but with scale normalized first, so it only looks at shape distortion; every model can be compared on it.

**Photos only**: every model receives only the photos, matching the official benchmark's `images_only` setting. The benchmark data ships every photo with its ground-truth intrinsics, depth and pose; the first version of the benchmark did not stop MapAnything from reading them, so those results are void (first row of Section 5). Control experiments that give MapAnything extra information are listed separately at the end of 4.1.

**Offline**: during the actual benchmark runs `HF_HUB_OFFLINE=1` was set and every proxy variable pointed to a closed port, so any network access fails immediately with an error (verified in practice).

**ETH3D split into indoor and outdoor**: of the 13 scenes, 7 are indoor (offices, labs, corridors, halls) and 6 are outdoor (courtyards, facades, lawns, etc.). Photographing your own room corresponds to the indoor scenes, so **the main numbers in the text all use ETH3D indoor**; the outdoor numbers are in the full data tables (Appendix B).

### 3.1 How reliable is the ground truth?

| Benchmark | Ground-truth source | Reliability | Notes |
|---|---|---|---|
| Geometry (ETH3D, ScanNet++) | Laser scanner (millimeter-level), camera poses registered to the scan | **High** | Camera travel and room dimensions are all physically plausible (office camera height 1.36–1.41 m) |
| SpatialLM layout | People annotating by hand on **noisy point clouds reconstructed from monocular video** | **Medium** | Of 957 walls, **61% have a wall height of exactly 2.80 m**, clearly a default value rather than a measurement, so this write-up does not report a "ceiling-height error"; 18% of the "doors" are wider than 1.2 m, i.e. passages / sliding doors were also labeled as doors |
| "Does it fit" | **A fit rule defined in this write-up**, applied to the human-annotated layouts | **Lowest** | Measures "whether the model's layout and the human layout agree under the same rule", not "whether the real sofa really fits"; fortunately only 4.3% of the ground-truth verdicts fall within ±10 cm of the threshold, so a few centimeters of annotation error rarely flip a verdict |
| Room size | Laser scan (ScanNet++ meshes with semantics; laser-depth fusion for the ETH3D office) | ScanNet++ **high**, ETH3D office **medium** | Physical ground truth, used specifically to check the length, width and ceiling height measured by the whole pipeline; see 4.6. 80% of the pixels in ETH3D's laser depth are empty, so the fused room may be incomplete, and it is less reliable than ScanNet++ |

---

## 4. Results

### 4.1 Geometric accuracy (8 photos)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/accuracy-8views-dark.svg">
  <img src="figures/accuracy-8views.svg" alt="Pose accuracy, shape error and direct measuring error of each model with 8 photos" width="100%">
</picture>

7 ETH3D indoor scenes × 5 photo sets (35 sets in total), **photos only**, Mac GPU, fp32:

| Model | Pose AUC@5 ↑ | AUC@30 ↑ | Shape error ↓ | Scale error ↓ | **Measuring error** ↓ | Latency | Peak GPU memory | Weight license |
|---|---|---|---|---|---|---|---|---|
| DA3-Giant | **74.9** | **93.5** | **1.6%** | — | — | 5.5 s | 14.5 GB | CC-BY-NC |
| DA3-Nested | 71.9 | 90.3 | 3.4% | **11.8%** | **10.8%** | 7.2 s | 16.7 GB | CC-BY-NC |
| DA3-Large | 58.3 | 86.2 | 3.1% | — | — | 4.2 s | 10.8 GB | ⚠️ Disputed |
| WorldMirror | 53.0 | 83.4 | 2.1% | — | — | 5.9 s | 10.9 GB | Hunyuan Community License |
| VGGT | 51.9 | 77.8 | 4.1% | — | — | 5.6 s | 12.0 GB | CC-BY-NC |
| MapAnything | 47.2 | 80.8 | 3.0% | 14.0% | 13.6% | 5.4 s | 10.9 GB | CC-BY-NC |
| Pi3 | 46.7 | 79.5 | 3.5% | — | — | 5.2 s | 5.5 GB | BSD-2 |
| MapAnything-Apache | 21.2 | 63.4 | 7.6% | 15.0% | 16.1% | 5.4 s | 10.9 GB | Apache-2.0 |
| AnySplat | 17.5 | 63.8 | 9.5% | — | — | 2.3 s¹ | 9.2 GB | MIT |

<sub>"—": the model does not output metric scale and cannot measure directly. ¹ AnySplat's backbone runs in bf16, the upstream default; all others are fp32. Numbers for the 6 outdoor scenes, ScanNet++ and 4 photos are in [results/tables.md](../results/tables.md).</sub>

> **Correction**: in the first version of this write-up, this table had MapAnything-Apache at a pose AUC@5 of 97.9 and a measuring error of 2.1%, ranked first. That was a benchmark bug: the model was peeking at the ground-truth intrinsics, depth and camera poses (see the first row of Section 5). The table above is the corrected photos-only result, under the same protocol as the other models.

This table should be read as two separate questions:

1. **Can it measure directly?** Only 3 of the 9 models output metric scale, and **with photos only, none of the three measures an unseen room accurately**: DA3-Nested has a measuring error of about 11%, MapAnything 14%, MapAnything-Apache 16%, which means a 2 m measurement is 20–30 cm off, not good enough to decide "does it fit". Real-world scale has to come from somewhere else; see the end of this section.
2. **Is the shape accurate?** With scale removed, DA3-Giant (1.6%) and WorldMirror (2.1%) have the best shape. As long as there is a reliable source of scale (the phone's AR tracking, LiDAR, or a known length), a model with an accurate shape can be used to measure.

Two more points:

* **The Apache version of MapAnything is clearly weaker than the CC-BY-NC version** (pose AUC@5 21 vs 47, shape error 7.6% vs 3.0%). This matches the official README calling it "slightly weaker", except the gap is bigger than "slightly". On ScanNet++ the two are close (79 vs 80), because ScanNet++ is in their training data.
* **AnySplat has the weakest geometry** (pose AUC@5 of only 17.5). Its goal is rendering novel views, and geometry is only a by-product; and its 3DGS rendering does not run on a Mac, so it has no advantage in this scenario.

#### Photos alone can't measure accurately: where does the scale come from?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/extra-inputs-dark.svg">
  <img src="figures/extra-inputs.svg" alt="Pose accuracy and measuring error of MapAnything-Apache with photos only, with intrinsics added, and with intrinsics and metric poses added" width="100%">
</picture>

Besides photos, MapAnything can also take camera intrinsics and camera poses. I used ground truth to simulate two kinds of information a phone can provide: the focal length in the photo's EXIF (= intrinsics), and the metric camera poses from ARKit / ARCore tracking. Real phone data has errors (AR tracking typically has 1–2% scale drift), so the table below is an upper bound. MapAnything-Apache, 8 photos, 5 sets per scene:

| Input | ETH3D indoor pose AUC@5 ↑ | Shape error ↓ | Scale error ↓ | **Measuring error** ↓ | ScanNet++ measuring error ↓ |
|---|---|---|---|---|---|
| Photos only | 21.2 | 7.6% | 15.0% | 16.1% | 3.6% |
| + intrinsics (EXIF focal length) | 40.9 | 5.6% | 18.3% | 15.6% | 3.6% |
| + intrinsics + metric poses (AR) | **96.1** | **3.3%** | **7.3%** | **7.7%** | **1.5%** |
| DA3-Nested, photos only (reference, non-commercial) | 71.9 | 3.4% | 11.8% | 10.8% | 7.4% |

* **With only the focal length, poses get better (21 → 41) but size measurement does not** (16.1% → 15.6%).
* **With metric poses, the poses are almost all correct (96) and the measuring error halves to 7.7%**, but that is still not accurate enough: the overall scale of the model's output does not fully follow the input poses and is still about 7% off.
* Since AR already provides the camera positions, the more direct approach is to **scale the model output as a whole to match the AR camera positions** (one similarity alignment on the camera centers; the "overall scale" in 4.6 is computed this way). This step works for any model, including DA3, which does not output metric scale. `deploy/recon.py --cameras` does this by default.

After scaling to the camera positions, the measuring errors on 8 ETH3D photos:

| Model · input | Weight license | ETH3D indoor pose AUC@5 | **Measuring error after scaling to the AR camera positions** (indoor / outdoor) |
|---|---|---|---|
| DA3-Giant · photos only | CC-BY-NC | 74.9 | **2.5%** / 2.2% |
| DA3-Large · photos only | ⚠️ Disputed | 58.3 | **4.0%** / 3.2% |
| MapAnything-Apache · + intrinsics + metric poses | Apache-2.0 | 96.1 | 6.8% / 11.7% |
| MapAnything-Apache · photos only | Apache-2.0 | 21.2 | 14.5% / 7.0% |

* **Once AR provides the scale, what is being compared is shape**: DA3 has the most accurate shape, and after scaling its measuring error is only 2.5–4%. Even with the AR poses, MapAnything-Apache is still about 6% off between depth and camera spacing in unseen scenes, so after scaling it is still at 6.8%.
* **But these sets have only 8 photos, taken close together**, and computing scale from camera positions is sensitive to the camera spacing. Switching to 16 photos taken all the way around the room (the ETH3D office in 4.6, the only whole room that no model has seen), the conclusion flips: MapAnything-Apache + AR poses gives layout length/width errors of +4 / +9 cm and +7 cm on ceiling height; DA3-Large scaled to AR gives −19 / −4 cm and +27 cm on ceiling height, and its own estimated camera positions are still 5 cm off the AR positions after alignment (MapAnything takes the AR poses as input and is only 0.5 cm off).
* Each approach wins on one side, and the sample is small, so this write-up's default remains **MapAnything-Apache + AR poses** (validated on 11 whole rooms, 4.6), with **DA3-Large + AR scale** (`--model da3_large --cameras ...`) as the second candidate, provided its disputed license is confirmed ([PRODUCTION.md](PRODUCTION.md)); when testing with real phone captures, run both and then decide (6.4). Full data in sections 1b and 1c of [results/tables.md](../results/tables.md).

### 4.2 A counterintuitive result: most models suddenly get worse on ScanNet++

The whole DA3 family and VGGT reach a pose AUC@5 of only 7–24 on the ScanNet++ rooms, versus 52–75 on ETH3D indoor. Checking the camera parameters: the ScanNet++ photos are **124° ultra-wide**, undistorted from a DSLR fisheye; ETH3D is 85°, and a phone's main camera is about 70°. The ray direction error (which reflects the model's estimate of focal length / field of view) agrees: DA3 is at 5.5–7.6° on ScanNet++, and only 0.8–1.5° on ETH3D indoor.

But the scenes in the two datasets also differ, so this alone does not prove that field of view is to blame. So I ran a **control experiment**: the same 10 rooms, the same sampled photos, the same 518×336 model input, only center-cropping the originals at native resolution to 85° horizontal (1752×1168 → 848×565), with the intrinsics and depth ground truth cropped to match.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fov-crop-dark.svg">
  <img src="figures/fov-crop.svg" alt="Pose accuracy and ray direction error of each model before and after cropping the ScanNet++ photos from 124° to 85°" width="100%">
</picture>

| Model | Pose AUC@5: 124° → 85° | Rooms (of 10) that improved | Ray direction error | Same model on ETH3D indoor |
|---|---|---|---|---|
| DA3-Nested | 20.3 → **77.6** | 10 | 5.5° → 0.7° | 71.9 |
| DA3-Giant | 18.8 → **74.8** | 10 | 5.5° → 0.8° | 74.9 |
| DA3-Large | 6.6 → **51.4** | 10 | 7.6° → 1.3° | 58.3 |
| VGGT | 24.2 → 20.2 | 4 | 1.9° → 4.1° | 51.9 |
| MapAnything-Apache | 78.7 → **6.9** | 0 | 0.3° → 4.1° | 21.2 |
| Pi3 | 87.8 → 64.0 | 0 | 0.2° → 0.8° | 46.7 |
| WorldMirror | 70.1 → 51.2 | 1 | 0.4° → 1.2° | 53.0 |

* **DA3: confirmed to be a field-of-view problem.** After cropping, all three DA3 models improve in all 10 rooms, getting back to roughly their own ETH3D indoor levels (Giant 74.8 vs 74.9), and the ray error drops to around 1°. At the same time, DA3-Nested's direct measuring error drops from 7.4% to 4.6%.
* **VGGT: not a field-of-view problem.** After cropping, its average actually falls from 24 to 20, with 4 rooms up and 6 down out of 10, and individual rooms jumping erratically between 1 and 67. It only scores 52 on ETH3D indoor as well, so it is simply unstable on this kind of room.
* **MapAnything-Apache is the exact opposite: it collapses after cropping**: 78.7 → 6.9, all 10 rooms down, ray error up from 0.3° to 4.1°, meaning it gets the focal length of the narrower field-of-view photos wrong. It also scores only 21 on ETH3D indoor, which is likewise 85°. Its training data includes the ScanNet++ training split (the same 124° camera), so the most likely explanation is overfitting to this kind of camera. Given ground-truth intrinsics, its ETH3D indoor pose AUC@5 rises from 21 to 41 (end of 4.1).
* **Pi3 and WorldMirror drop after cropping** (88 → 64, 70 → 51). Cropping means each photo sees less and the photos overlap less with one another; that is the cost of cropping itself. DA3 still recovers sharply after paying this cost, which is further evidence that its problem is field of view.
* Pi3 and WorldMirror do even better on the 124° originals than on ETH3D, possibly because their training data contained this kind of camera.

Conclusion: **for phone photos, the ETH3D indoor numbers are the more useful reference.** Field of view affects different models in opposite directions: DA3 collapses on ultra-wide, and MapAnything-Apache cannot estimate the focal length correctly at a narrow field of view. A phone's main camera is about 70° and its 0.5× ultra-wide about 120°; both differ from the DSLR photos here and were not tested. In practice: **always shoot with the 1× main camera, and pass the focal length from the photo EXIF to the model as intrinsics** (both MapAnything and DA3 support this), instead of letting the model guess the field of view.

> This experiment can only make the field of view narrower, not wider, so what it answers is "what happens to the same photos with a somewhat narrower view". What happens when "an ultra-wide captures more from the same position" still needs to be verified with real phone captures.

### 4.3 4 photos or 8?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/views-4-vs-8-dark.svg">
  <img src="figures/views-4-vs-8.svg" alt="Pose accuracy, shape error and run time with 4 vs 8 photos" width="100%">
</picture>

* **Run time is roughly proportional to the number of photos**: every model gets more than twice as slow going from 4 to 8 photos (MapAnything-Apache 2.6 → 5.4 s).
* **Accuracy changes little**: the measuring errors of the three metric models barely move (DA3-Nested 11.0% → 10.8%, MapAnything 14.0% → 13.6%, MapAnything-Apache 16.9% → 16.1%). Going up to 16 photos is the same: MapAnything-Apache on ETH3D indoor has a measuring error of 14.8%, a pose AUC@5 of 19.5 and an inference time of 12.2 s (pipes has only 14 photos, so photos are drawn repeatedly following the official sampling rule). **With photos only, taking more photos does not solve the scale problem.** The largest drops in shape error are DA3-Giant (2.7% → 1.6%) and WorldMirror (3.5% → 2.1%).
* A few models' AUC@5 is actually slightly lower with 8 photos (DA3-Large 62 → 58, VGGT 55 → 52). This is not entirely a regression: with more photos there are more camera pairs to compare, and more of them are hard pairs with very different viewpoints.
* Note that every photo set here was **selected for covisibility**. When a user actually photographs a whole room, 4 photos cannot possibly cover four walls; the room-size comparison (4.6) uses 8 / 16 / 32 photos, and 20–30 photos are recommended for deployment.

### 4.4 Speed: full precision vs half precision

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/speed-vs-accuracy-dark.svg">
  <img src="figures/speed-vs-accuracy.svg" alt="Inference time and pose accuracy of each model with 8 photos" width="100%">
</picture>

Apart from AnySplat (2.3 s, but the weakest geometry) and DA3-Large (4.2 s), every model takes between 5 and 7.2 s for 8 photos, so speed is not what decides the choice of model. With photos only, the most accurate poses come from DA3-Giant and DA3-Nested, and they are no slower than the rest.

**Half precision (bf16) is a free 2.7× speed-up for MapAnything, VGGT and WorldMirror (4 of the 9 models); the others gain nothing:**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fp32-vs-bf16-dark.svg">
  <img src="figures/fp32-vs-bf16.svg" alt="Inference time of each model in fp32 and bf16" width="100%">
</picture>

ScanNet++, 10 rooms × 2 sets, 8 photos per set, Mac GPU:

| Model | Time, fp32 → bf16 | Speed-up | Pose AUC@5 | Shape error | Measuring error | Peak memory |
|---|---|---|---|---|---|---|
| **MapAnything-Apache** | 5.3 → **2.0 s** | **2.7×** | 80.6 → 80.4 | 1.18% → 1.18% | 3.73% → 3.73% | 10.9 → 13.0 GB |
| MapAnything | 5.4 → 2.0 s | 2.7× | 81.5 → 81.1 | 1.12% → 1.11% | 2.77% → 2.79% | 10.9 → 13.0 GB |
| VGGT | 5.6 → 2.1 s | 2.7× | 26.1 → 26.5 | 3.35% → 3.38% | — | 12.0 → 11.9 GB |
| WorldMirror | 5.5 → 2.1 s | 2.7× | 71.3 → 71.1 | 1.34% → 1.43% | — | 10.9 → 10.8 GB |
| DA3-Nested / Giant / Large | Essentially unchanged | 1.0× | Essentially unchanged | Essentially unchanged | Essentially unchanged | — |
| AnySplat | 1.9 → 2.0 s | 0.9× | 15.3 → 15.6 | 7.9% → 8.0% | — | 9.2 → 7.0 GB |
| Pi3 | Not supported | — | — | — | — | — |

* **MapAnything in bf16: accuracy completely unchanged, 2.7× faster.** The ScanNet++ data in the table above comes from the same source as its training data, so MapAnything-Apache was also re-run on the unseen ETH3D: indoor pose AUC@5 21.2 → 21.2, direct measuring error 16.1% → 16.2%, 8 photos 5.4 → 2.2 s. The deployment script uses bf16 by default on the Mac GPU (`--precision auto`) and still uses fp32 on CPU. On the 24 photos of the end-to-end ScanNet++ demo (room 95b9971d01, `results/demo_95b9971d01`), reconstruction went from 20.8 s down to 8.7 s.
* DA3's code forces the depth head and the pose solve to fp32 (`autocast(enabled=False)`), and in practice half precision gives almost no speed-up; AnySplat's backbone is already bf16.
* Pi3 errors out in bf16: SVD on MPS only supports fp32.
* In the benchmark (without low-memory mode), MapAnything's peak memory is actually about 2 GB higher in bf16; the deployment script has low-memory mode on by default, and the measured bf16 peak there is 10.4 GB, the same as fp32 (see 4.5).

### 4.5 Mac GPU or CPU only?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cpu-vs-gpu-dark.svg">
  <img src="figures/cpu-vs-gpu.svg" alt="Run time and memory of the same pipeline on the Mac GPU and on CPU only" width="100%">
</picture>

The same 8 photos through the full pipeline (excluding model loading, about 11 seconds, which happens only once at startup), with nothing else running on the machine; reconstruction was run twice for each setting:

| Setting | Reconstruction (MapAnything-Apache) | Layout (SpatialLM) | Total | Peak reconstruction memory |
|---|---|---|---|---|
| **Mac GPU, bf16 (deployment default)** | **2.4 s** | 4.3 s | **about 7 s** | 10.4 GB |
| Mac GPU, fp32 | 5.8–6.3 s | 4.1–7.0 s | about 13 s | 10.4–10.9 GB |
| CPU, PyTorch default (only 2 threads) | 21.5–22.0 s | 12.1 s | about 34 s | 16.3 GB |
| CPU, 6 threads | 17.7–18.0 s | 11.9 s | about 30 s | 20.5 GB |
| CPU, 12 threads | 17.0–17.4 s | 11.6 s | about 29 s | 20.6 GB |
| **CPU, 12 threads + low-memory mode** | **14.1–14.2 s** | 8.6 s | **about 23 s** | **10.4 GB** |

* **CPU only works fine**: the whole pipeline takes about 2× the time of GPU fp32 and about 3× the time of GPU bf16. The few CUDA-dependent pieces (sparse convolution, flash-attn, torch_scatter) were all replaced with pure-PyTorch implementations.
* **CPU and GPU give the same results**: for the same photos, the camera positions computed on the two differ by less than 0.001 mm.
* **On CPU, always turn on MapAnything's low-memory (chunked) mode**: it is faster, halves the memory, and runs even on a 16 GB machine. The deployment script turns it on by default.
* PyTorch on the M6 uses only 2 threads by default; going to 12 threads is only about 20% faster, because most of the extra cores are slow efficiency cores.
* These are M6 CPU numbers (very strong single-core performance); Intel / AMD servers were not tested, and these numbers do not carry over to them directly.

### 4.6 Room size vs laser-scan ground truth

The geometry benchmark above has only 8 **mutually overlapping** photos per set, covering just one corner of a room. When you actually photograph a room, the photos go all the way around, with less overlap and larger differences in viewpoint. So I also took 16 photos, sampled evenly from each capture sequence, in 11 real rooms with laser scans, ran the whole pipeline, and compared against the length, width and ceiling height measured by the laser.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/room-size-vs-laser-dark.svg">
  <img src="figures/room-size-vs-laser.svg" alt="Length, width and ceiling-height errors and overall scale error for 11 rooms" width="100%">
</picture>

| 11 rooms, 16 photos each | Median side-length error | Max | Sides within 10 cm | Median ceiling-height error |
|---|---|---|---|---|
| Measured directly on the photo point cloud | 13 cm (3.7%) | 56 cm | 45% | 5 cm |
| SpatialLM layout | 14 cm (4.1%) | 65 cm | 36% | 5 cm |
| **+ AR poses**, measured directly on the photo point cloud | **4.9 cm (1.6%)** | **22 cm** | **73%** | **2.4 cm** |
| **+ AR poses**, SpatialLM layout | **4.2 cm (1.3%)** | **25 cm** | **73%** | **2.3 cm** |

The last two rows use the same 16 photos, but `deploy/recon.py --cameras` is also given each photo's intrinsics and metric camera pose (ARKit / ARCore simulated with ground truth), and the result is scaled to meters by the camera positions (end of 4.1). **The median side-length error drops from 14 cm to 4 cm, and the maximum from 65 cm to 25 cm.** The three rooms whose scale was furthest off improve the most: 0eba3981c9 from −52 / −65 cm to −14 / −15 cm, a4c043ac48 from +41 / +14 cm to +19 / +1 cm, 7c31a42404 from +15 / +15 cm to −2 / 0 cm. The largest remaining error is the long side of 13b4efaf62 at −25 cm, and that is no longer a scale problem: this room's point cloud is itself 22 cm shorter than the laser (19 cm shorter with photos only as well), most likely because the wall at that end was not fully captured in the 16 photos. Real AR tracking has 1–2% scale drift, which on a 4 m wall is another 4–8 cm, so real-world results will fall between these two rows and need to be verified with a real phone (6.4). Full data in [`results/room_size_ar/`](../results/room_size_ar).

Below, first the photos-only case:

I also computed each room's **overall scale** separately from the camera positions (a similarity alignment of the 16 predicted camera positions to the true positions): the median error is 2.6%, and 7 of the 11 rooms are within 3%, but 3 deviate clearly:

* **a4c043ac48, +22%** (the point cloud's side lengths are also about 10% too large, and the ceiling height is 35 cm too high);
* **0eba3981c9, −7%**: the largest room (7.8 × 7.8 m); length and width are both more than 50 cm too small, and the ceiling height is 28 cm too low;
* **7c31a42404, +7%**.

Conclusions:

* **In 6 of the 11 rooms, both sides are within 15 cm.** The error comes mainly from the overall scale being a few percent off; the shape itself is very accurate (overlaid in the laser coordinate frame, the wall lines essentially coincide).
* **10 of these 11 rooms come from ScanNet++, the same source as MapAnything's training data** (same camera, same kind of room), so the numbers here are optimistic. In the benchmark with photos only, MapAnything-Apache's scale error is 3.5% on ScanNet++ and 15% on the unseen ETH3D indoor scenes (4.1). The only unseen room is the ETH3D office: with 8 / 16 / 32 photos its overall scale is off by +9.0% / +0.1% / +2.0% respectively. One room proves nothing; across all 7 ETH3D indoor scenes with 16 photos, the measuring error is still 14.8% (4.3).
* So "does it fit" must leave a margin: when the free space is only slightly longer than the furniture, answer "please check" rather than give a hard verdict (see 6.4); better still, let the phone provide the scale (see the end of 4.1).
* **Ceiling height is very accurate** (median 5 cm), unless the overall scale itself is off.
* **Measuring the room with SpatialLM is no more accurate than measuring the point cloud directly.** Its value is in recognizing doors, windows and existing furniture; the room's length and width can be computed straight from the point cloud, and that step is not restricted by SpatialLM's non-commercial license.

**Does taking more photos help?** The same 11 rooms, with 8, 16 and 32 photos sampled evenly from the capture sequence, looking only at the reconstruction step:

| Per room | Median overall scale error | Worst room | Rooms within 3% | Median point-cloud side-length error | Max side-length error | Reconstruction time (fp32) |
|---|---|---|---|---|---|---|
| 8 photos | 2.8% | 26.6% | 7 / 11 | 11 cm | 115 cm | 5.8 s |
| 16 photos | 2.6% | 21.9% | 7 / 11 | 13 cm | 56 cm | 12.7 s |
| **32 photos** | **2.2%** | **8.9%** | **8 / 11** | 12 cm | 52 cm | 32.0 s |

* **More photos mainly eliminate the "blow-ups"**: the worst room, a4c043ac48, is 27% too large with 8 photos, 22% with 16, and down to 6% with 32. The median error changes little.
* **Two rooms are off no matter how they are photographed**: 0eba3981c9 is always 7–8% too small, and 7c31a42404 always 7–9% too large. This is a systematic bias of the model on these two rooms; more photos cannot fix it, and it can only be handled by leaving a margin or by having the user provide a known length (for example, measuring a door width) to correct it.
* More photos are not slow either: with the deployment script's default settings (Mac GPU, bf16), 26 photos of the ETH3D office took 9.5 s to reconstruct plus 7 s for the layout, about 17 s in total. **Guide users to take 20–30 photos.**

> I initially got this section's ground truth wrong: the first version used "median of the ceiling points minus median of the floor points" as the gravity direction, and when the ceiling was not fully scanned this direction could tilt by up to 16°, making rooms measure 5–10% too large or too small. Only after switching to the normal of a fitted floor plane did I get the results above; I also confirmed that the gravity direction the pipeline estimates on its own differs from the laser floor normal by only 0.2–2°.

### 4.7 SpatialLM layout recognition

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/spatiallm-f1-dark.svg">
  <img src="figures/spatiallm-f1.svg" alt="SpatialLM's per-category F1 on the 107 test rooms, compared with the official README" width="100%">
</picture>

All 107 scenes of the official test set, the official evaluation script, the official decoding parameters (random sampling, temperature 0.6):

| Category | This Mac | Official README | Difference |
|---|---|---|---|
| Wall | 56.2 | 68.2 | −12.0 |
| Door | 41.4 | 47.4 | −6.0 |
| Window | 36.4 | 51.4 | −15.0 |
| Bed | 96.8 | 95.2 | +1.6 |
| Sofa | 79.3 | 69.1 | +10.2 |
| Nightstand | 67.0 | 67.0 | 0 |
| Coffee table | 57.9 | 64.9 | −7.0 |
| Chair | 25.8 | 32.3 | −6.5 |

* **Furniture largely matches**: some higher, some lower, close to the official numbers on average, which shows that the Mac port (pure-PyTorch sparse convolution, attention with flash-attn turned off) is correct overall.
* **Walls, doors and windows are systematically 6–15 points lower.** There are 957 walls, so the wall F1 is statistically very stable, and a 12-point gap does not look like random-sampling noise. I went through the possible causes one by one:

  | Check | Wall | Door | Window | Conclusion |
  |---|---|---|---|---|
  | 107 scenes, random sampling (official setting) | 56.2 | 41.4 | 36.4 | Baseline |
  | 107 scenes, greedy decoding | 57.4 | 42.1 | 39.6 | Not sampling randomness |
  | First 50 scenes, random sampling with 4 different seeds | 58.7–61.3 | 36.2–39.0 | 38.6–45.5 | Seeds differ by only 2–3 points (7 points for windows), far less than the gap to the official numbers |
  | First 30 scenes, Mac GPU bf16, greedy | 62.9 | 38.7 | 39.4 | |
  | First 30 scenes, CPU fp32, greedy | 62.5 | 39.1 | 40.8 | Almost identical to the previous row: not an MPS or bf16 numerical issue |
  | First 30 scenes, sparse convolution kernel mirrored, greedy | 36.0 | 8.8 | 19.8 | All furniture at 0: the current kernel orientation is correct, and with it mirrored the model goes "blind" |

  Preprocessing, prompts and decoding parameters all call the functions in the official `inference.py` directly, and were checked item by item against the official code. The only remaining differences are the sparse convolution (rewritten in pure PyTorch) and the attention implementation (with flash-attn off it uses PyTorch's standard attention, which is mathematically equivalent). The sparse convolution was compared element by element with PyTorch's built-in 3D convolution (error about 1e-5), and its orientation is confirmed by the last row of the table above.

  I also checked two more things: the comparison really is against the SpatialLM1.1-Qwen-0.5B column of the README (not Llama-1B); and the evaluation script comes from the pinned official commit (after PR #133 was merged), which already includes the door/window metric fix (#88) mentioned in the README.

  **Conclusion: the cause of the gap was not found.** Sampling randomness, MPS / bf16 numerical error, kernel orientation, comparing against the wrong model, and the evaluation script version have all been ruled out. Beds, sofas and nightstands match the official numbers or do better, which shows the model itself runs correctly. I don't have an NVIDIA GPU, so I can't run the original CUDA code on the same machine for comparison; all I can do is record it as it is: on this machine, walls / doors / windows are 6–15 points below the official report, so use this machine's numbers when making estimates.
* **Large items are recognized well; small items and things against the wall poorly**: bed 97%, sofa 79%, while cabinets, side tables and stools are only 6–11%. For "does it fit", missing one cabinet means treating the space it takes up as empty floor.
* Speed: a median of 9 s per scene (Mac GPU, about 66 tokens/s); rooms with many points and a lot of furniture need to output more tokens, and the slowest tenth take more than 28 s.

### 4.8 The "does it fit" verdict

The rule is in [`deploy/fitcheck.py`](../deploy/fitcheck.py): pure 2D floor-plan geometry, no model at all:

1. Build the floor polygon from the wall lines (L-shaped rooms and multiple rooms both work);
2. Lay a strip "furniture depth + 5 cm" wide in front of each wall;
3. Subtract from this strip: other walls, the passage to keep clear in front of doors (door width × 0.6–0.9 m), windows whose sill is lower than the furniture, and existing floor-standing furniture that reaches below the new item's top, whatever its own height (using its true rotated footprint; ceiling lamps, wall paintings, rugs and curtains don't count);
4. If the longest remaining continuous free stretch is ≥ the furniture length + 5 cm on each side, and the wall is taller than the furniture, then "it fits against this wall".

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fit-example-dark.svg">
  <img src="figures/fit-example.svg" alt="Sofa fit check on the human-annotated layout and on the SpatialLM layout of the same room" width="100%">
</picture>

This figure also shows where the errors come from: SpatialLM missed the door on the left wall, so the free stretch on the left wall went from 2.79 m to 4.17 m. The verdict (fits) did not change, but if the sofa were a bit longer, it would have been placed across the doorway.

> The first version of the rule had a bug: it treated any furniture "whose center was not far from the line the wall lies on" as blocking that wall, and ignored height. As a result, a large wardrobe against one wall also blocked the perpendicular wall, ceiling lamps counted as obstacles, and almost every room was judged "does not fit". The current version decides by true footprint and height.

**This step is the weakest link in the whole pipeline.** I validated it on the SpatialLM test set: the same rule is applied to the layout SpatialLM recognized and to the human-annotated layout, and I check whether the two verdicts agree. 5 kinds of furniture were tested: three-seat sofa, double bed, wardrobe, desk, bookshelf.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fit-reliability-dark.svg">
  <img src="figures/fit-reliability.svg" alt="Verdict accuracy, false 'fits' and false 'does not fit' for three sources of obstacles" width="100%">
</picture>

* **Accuracy alone is misleading.** The verdicts on SpatialLM layouts agree with the human ones 83% of the time, but in most rooms bookshelves and desks always fit and double beds never do, so guessing the more common answer for each kind of furniture would also be right 83% of the time.
* **The real problem is "says it fits when it actually does not", as high as 31%.** That is exactly the kind of mistake that leads to returns. The cause is that SpatialLM misses a lot of furniture (in 4.7, cabinets, side tables and stools have an F1 of only 6–11%), and as far as the rule is concerned, missed furniture is empty floor.
* **Using only the point cloud is too conservative in the other direction.** Treat every place with points between 8 cm above the floor and the furniture height as an obstacle (points within 25 cm of a wall count as the wall itself), without recognizing what it is: false "fits" drop to 10%, but "says it does not fit when it actually does" rises to 28%, because clutter, curtains and reconstruction noise in the point cloud all become obstacles too.
* **Answering only when the two opinions agree, and asking the user to check when they don't**, works best: 76% of cases get a direct answer, with 90% accuracy on that portion, and false "fits" drop to 11%; the remaining 24% get the prompt "please check whether there is anything in front of this wall". This logic is already built into `deploy/layout.py` and `scripts/field_test.py`, which return `fits` / `does_not_fit` / `please_check`.

The point-cloud method's three parameters (minimum number of points per cell, how close to a wall counts as the wall itself, how large a cluster must be to count as an obstacle) were tuned only on the first 30 rooms; the numbers above all come from the other 77 rooms.

**The decoding method does not affect accuracy, but it does affect stability.** SpatialLM officially uses random sampling (temperature 0.6). Sampling the same room 5 times:

| First 50 rooms × 5 kinds of furniture | Verdict accuracy | Says it fits when it actually does not | Says it does not fit when it actually does |
|---|---|---|---|
| Official random sampling, 1 run | 82.8% | 25.6% | 12.8% |
| Greedy decoding, 1 run | 81.2% | 29.1% | 13.4% |
| Random sampling, 5-run vote | 81.2% | 27.9% | 14.0% |

On these 50 rooms the three are about the same, and none is clearly better. But the 5 random-sampling runs **contradict each other in 23% of cases**, and in as many as 40% for the three-seat sofa: if a user uploads the same set of photos again, the verdict may flip. So the deployment script uses greedy decoding by default, and the same set of photos always gets the same answer; voting costs 4 times more time and buys no extra accuracy.

Greedy decoding has one pitfall: **7 of the 107 scenes fell into a repetition loop**, writing the same box word for word hundreds of times until hitting the 4096-token limit, which takes 1 minute on the Mac GPU (only 3 out of 200 random-sampling runs did this). The deployment script adds a check: when the same box appears 3 times in a row, it stops and re-runs with random sampling under a fixed seed. A fixed seed is equally reproducible on the same machine, and the room that got stuck in the loop finished after 600 tokens on the re-run.

### 4.9 End-to-end example

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/showcase-office-dark.svg">
  <img src="figures/showcase-office.svg" alt="ETH3D office: photos, reconstructed point cloud, automatic layout and desk placement" width="100%">
</picture>

The ETH3D office, 12 photos: MapAnything-Apache reconstruction 9 s (fp32), SpatialLM layout 5 s, both on the Mac GPU. It recognized 4 walls, 1 door and 1 window, and the cluster of office desks in the middle was recognized as one big "desk" box; a 1.2 × 0.6 m desk fits in 3 positions. The room was recognized as 4.5 × 3.4 m with a ceiling height of 4.1 m (laser measurement: 4.4 × 3.1 m, ceiling height 4.0 m; see 4.6).

The same set of photos was also run as a smoke test through the local HTTP API `deploy/serve.py`: 4 photos, it returned 200, in 5.3 s in fp32 and 4 s in the default bf16, and the zip archive contained the point cloud, camera parameters and metadata.

---

## 5. Running on a Mac: pitfalls we hit

| Problem | Symptom | Fix |
|---|---|---|
| **MapAnything peeked at the ground truth during the benchmark** | In the first-version results MapAnything had a pose AUC@5 ≈ 98 and a measuring error of about 2%, far ahead of the rest | The config of the HF weights turns on all geometric inputs (intrinsics, depth, poses) by default, and the benchmark data ships every photo with its ground-truth intrinsics and ground-truth depth; the first version of the benchmark fed the whole batch straight to the model, so it used them. The official benchmark script turns these inputs off with `model/task=images_only`. After the fix everything was re-run with images only (`--mapa-inputs images`); the old results are kept in [`results/dense_n_view_mapa_gt_inputs/`](../results/dense_n_view_mapa_gt_inputs) for comparison. The deployment code goes through `infer()` and passes only images, so it is not affected |
| MPS matrix multiply hangs | MapAnything's official `infer()` hangs on the GPU; traced to a `torch.bmm` that recovers the intrinsics from the rays: shape [1,2,2912]×[1,2912,2] always hangs, while N=64 finishes in 0.03 s (torch 2.15 + macOS 27.2) | Replaced with an equivalent element-wise multiply-add; the intrinsics recovered on CPU/GPU differ from ground truth by < 1e-4 pixels ([`patches/map-anything.patch`](../patches/map-anything.patch)) |
| MPS does not support float64 | AnySplat's positional encoding errors with "Cannot convert a MPS Tensor to float64" | Use float32 on MPS instead ([`patches/AnySplat.patch`](../patches/AnySplat.patch)) |
| Two OpenMP runtimes conflict | OMP Error #15 when importing DA3 (the libomp bundled with pycolmap conflicts with PyTorch's) | Made the colmap export lazy-loaded, instead of suppressing the error with `KMP_DUPLICATE_LIB_OK` ([`patches/Depth-Anything-3.patch`](../patches/Depth-Anything-3.patch)) |
| CUDA-only dependencies | SpatialLM's spconv, flash-attn and torch_scatter have no packages for the Mac | Rewrote `SubMConv3d` and the other ops in pure PyTorch ([`bench/shims`](../bench/shims)), with an error of about 1e-5 against PyTorch's built-in 3D convolution; flash-attn disabled |
| xformers installed as a side effect of a dependency | May change the attention implementation of DINOv2 / DA3 | Uninstalled; an SDPA stand-in is used only in the AnySplat process |
| Unified memory overrun | Three GPU jobs running at once, swap reached 47 GB | All GPU jobs are queued and run one at a time |
| MPS cache keeps growing | Running SpatialLM over 107 scenes in a row, process memory grew to 27 GB and heavy paging started, slowing each scene from a dozen-odd seconds to a minute | `gc.collect()` + `torch.mps.empty_cache()` after each scene; memory stays at 4–9 GB, and speed recovers to 5–23 s / scene ([`bench/spatiallm_mps.py`](../bench/spatiallm_mps.py)). A deployment where one long-lived process serves many requests needs to do the same |
| Greedy decoding gets stuck in a loop | With greedy decoding, SpatialLM writes the same box hundreds of times in 7 / 107 scenes, until hitting the 4096-token limit | In deployment, detect "the same box 3 times in a row", stop, and re-run with random sampling under a fixed seed (`RepeatedBoxGuard` in `bench/spatiallm_mps.py`) |
| SVD on MPS does not support bf16 | Pi3 in bf16 errors with `linalg.svd: the MPS backend supports only float32` | Pi3 runs in fp32 only |
| Default CPU thread count | PyTorch uses only 2 threads | Added `--threads` to the deployment scripts |
| open3d 0.20 | Depends on Homebrew's libusb | The SpatialLM environment uses 0.19 |

## 6. Recommendations

### 6.1 Recommended pipeline

The model comparison behind this table, the licenses, ARKit / ARCore details and app/server integration are in [PRODUCTION.md](PRODUCTION.md).

| Step | Recommendation | Rationale | License |
|---|---|---|---|
| Photos → metric point cloud | **MapAnything-Apache + camera poses from phone AR** | With photos only, all three metric models have measuring errors of 11–16% in unseen rooms, not enough to decide whether something fits. Adding the AR intrinsics and metric poses, then scaling as a whole to the AR camera positions, gives a median side-length error of 4 cm and a maximum of 25 cm on the 11 laser-scanned rooms (4.6). Commercial use allowed, and it can take intrinsics and poses directly | Apache-2.0, commercial use allowed |
| Second candidate | DA3-Large + AR scale (`--model da3_large --cameras ...`) | A measuring error of 4.0% on 8 ETH3D photos after scaling to the AR camera positions, better than MapAnything-Apache's 6.8%; but worse on the only unseen whole room (the office) (end of 4.1). Run both when validating with real phone captures | ⚠️ Disputed (model card Apache-2.0, GitHub README CC BY-NC 4.0): treat as non-commercial until confirmed |
| Fallback without AR | Have the user measure one known length (e.g. a door width) and scale everything by it | The shape error is only 1.6–7.6%; one reliable length restores the scale but not the shape. A typed ceiling height was tested later and is not good enough: [PRODUCTION.md, section 5](PRODUCTION.md#5-without-ar-a-user-entered-wall-height-tested-not-good-enough) | — |
| Point cloud → walls, doors, windows, furniture | SpatialLM1.1-Qwen-0.5B, **greedy decoding** | The only open-source model that produces a structured room directly from a point cloud; greedy decoding guarantees that the same set of photos always gets the same answer, and the fit verdicts are as accurate as with the official random sampling (4.8) | **CC-BY-NC, no direct commercial use** |
| Fit check | This repo's `deploy/fitcheck.py`, **answering only when the furniture boxes and the point cloud agree** | The rule is transparent and can be adjusted to business needs (how much space to leave in front of doors, which furniture counts as an obstacle); when the two disagree, the user is asked to check (4.8) | This repo's code |
| Photorealistic walkthrough (optional) | On a CUDA machine, train 3DGS with gsplat from the point cloud and cameras of the first step | Not needed to decide whether something fits | — |

> **Update (2026-12-24):** all three jobs now have a replacement that is licensed for commercial use, including L-shaped rooms, doors and windows, and whole homes: [FLOORPLAN.md](FLOORPLAN.md). The rest of this section is the state before that.

**SpatialLM's license is the roadblock for commercial use.** Fortunately, the data in this write-up shows that two of the three jobs it does can be done without it:

* **Room length/width and ceiling height**: measure them directly from the photo point cloud, which is as accurate as the SpatialLM layout (4.6: median side-length error 13 cm vs 14 cm). This uses the 1%–99% percentile range of the aligned point cloud, which only suits ordinary rectangular rooms; L-shaped rooms need additional wall extraction, which I have not tested.
* **Whether existing furniture is in the way**: the occupied area can be read directly from the point cloud (4.8), without recognizing what the furniture is.
* **Doors and windows**: for now this cannot be done without a recognition model. Options are to negotiate a license, to have the user tap the position of the door on a photo in the app, or to switch to Apple RoomPlan on iOS (requires an iPhone / iPad with LiDAR, not open source).

### 6.2 Where to deploy

| Option | One full run (8 photos) | Suited for |
|---|---|---|
| Apple Silicon Mac, GPU | About 7 s (bf16); a whole room with 26 photos about 17 s | Prototypes, demos, local offline use |
| CPU-only machine | About 23 s (M6 CPU, low-memory mode, 10 GB of memory) | Servers without a GPU; speed needs to be measured on the target machine |
| NVIDIA GPU in the cloud | Not tested | Production service; runs the original CUDA code, and can run 3DGS as well |

If the agent runs in a sandbox without a GPU (the Managed Agents used in the prototype very likely do; I have not verified this), the smoothest approach is to wrap steps one and two as an HTTP service (`deploy/serve.py` is a minimal example), deploy it on a Mac or a GPU machine, and have the agent call it as a tool.

### 6.3 Photo-taking guidance (put it straight into the app's onboarding)

* **Take the photos inside an AR session** (ARKit on iOS, ARCore on Android), recording each photo's camera intrinsics and metric camera pose at the same time, and pass them along to the reconstruction model. This is the biggest difference between photos only and accurate measurement (end of 4.1).
* **Always use the 1× main camera.** The control experiment in 4.2 shows that field of view affects different models in opposite directions: DA3's poses collapse on ultra-wide, and MapAnything-Apache cannot estimate the focal length correctly at a narrow field of view. Correction (2026-12-24): passing the intrinsics is not enough for MapAnything-Apache, which ignored them on rendered 67° photos; `deploy/recon.py --cameras` now also pads the photos to the field of view the model knows ([FLOORPLAN.md](FLOORPLAN.md#the-one-fix-that-mattered-most)).
* **20–30 photos, with more than half overlap between neighboring photos**, walking a full loop along the walls (4.6: 32 photos avoided one blow-up room whose scale was 22% off with 16); or shoot a video going around the room and extract a frame about every 0.5 seconds.
* **Capture every corner, and get the wall–floor and wall–ceiling junctions in frame.** Ceiling height and wall lines depend on exactly these.
* Avoid large mirrors, glass and backlit windows.

### 6.4 Check once with a tape measure before launch

The public benchmarks contain no homes and no phone photos, so before launch it is worth spending an afternoon validating in 3–5 real rooms:

1. For each room, take 20–30 photos following 6.3 and put them in `<folder>/<room_name>/photos/`; when shooting inside an AR session, save each photo's intrinsics and metric camera pose as `<folder>/<room_name>/ar_cameras.json` (format at the top of `deploy/recon.py`), and the script will use them automatically;
2. Measure the floor's length, width and ceiling height with a tape measure or laser distance meter, then pick one or two pieces of furniture and note whether they "actually fit", and fill this in to `<folder>/tape.csv` following [`docs/field_test_template.csv`](field_test_template.csv);
3. Run `envs/spatiallm/bin/python scripts/field_test.py --field <folder>` to get each room's size error and a table of which fit verdicts were right or wrong; then run it again with `--model da3_large` to compare the second candidate (results in `results_da3_large.md`).

For reference, among the 11 laser-scanned rooms in 4.6, with only 16 photos, 6 had both sides measured directly from the point cloud within 5%, and the worst was 9–10% off; with AR poses, the median side-length error is 4 cm and the maximum 25 cm. So the recommendation is:

* In the tape-measure check, if every room's side-length error is within 5% and all of the "confident answer" fit verdicts are right, you can launch;
* Should there also be a rule to "answer please check when the free space is longer (or shorter) than the furniture by less than 5% of the wall length"? I estimated this with a simulation: the 107 human-annotated rooms were scaled up and down by the 11 overall scale errors measured in 4.6, with the furniture dimensions unchanged, and the 5 kinds of furniture were judged again:

  | Photos | Safety band | Share answered directly | Says it fits when it actually does not | Flips caught |
  |---|---|---|---|---|
  | 16 | None | 100% | 7.0% | — |
  | 16 | 5% of wall length | 92% | 4.9% | 43% |
  | 32 | None | 100% | 4.5% | — |
  | 32 | 5% of wall length | 92% | 2.7% | 51% |

  Looking at scale error alone, only 2–3% of verdicts flip, far less than the error from SpatialLM recognition (4.8). The 5% safety band turns another 8% of answers into "please check" and catches about half of the flips; the other half it cannot catch come from rooms whose scale is off by more than 5%, where a wider safety band only treats the symptom; the real fix is AR poses (in 4.6, rooms like these all came back within 5% once AR was added) or having the user measure a known length. `deploy/layout.py --safety-band 0.05` turns this rule on (off by default); whether it is worth the extra 8% of "please check" is a product trade-off. Full data in [`results/fit_eval/scale/`](../results/fit_eval/scale).

## 7. Limitations

* **No real phone captures.** The photos in the geometry benchmark were all taken with DSLRs (ETH3D undistorted to 85°, ScanNet++ 124°), and the scenes are office buildings, labs and corridors, not homes. Phone photos differ from them in field of view (main camera about 70°), auto exposure and HDR processing. Section 6 gives a way to validate with a tape measure.
* **Small samples.** ETH3D indoor has only 7 scenes × 5 photo sets, ScanNet++ uses only the 10 smallest rooms of the test set (limited by download size), and the room-size comparison has only 11 rooms. Don't take rankings separated by a few percent too seriously.
* **Training-data overlap.** MapAnything's training data includes the ScanNet++ training split; the tests use new rooms from the test split, but the capture device and room style are the same, so its numbers on ScanNet++ are optimistic (with photos only, pose AUC@5 is 21 on ETH3D indoor and 79 on ScanNet++). In the room-size comparison in 4.6, 10 of the 11 rooms are from ScanNet++, so it is optimistic as well. ETH3D is unseen by every model.
* **SpatialLM's input distribution is different.** The SpatialLM-Testset point clouds come from MASt3R-SLAM video reconstruction, while the pipeline recommended here uses MapAnything point clouds. The F1 on the former only shows that "the Mac port runs correctly, and roughly how strong the model is"; for how the pipeline itself performs, see the room-size comparison in 4.6.
* **The AR poses are simulated from ground truth.** Real ARKit / ARCore has 1–2% scale drift, walking around a room adds accumulated error, and the intrinsics are only approximate; the "+ AR poses" numbers at the end of 4.1 and in 4.6 are all upper bounds. The `deploy/recon.py --cameras` code path has been tested on the benchmark photos, not on real phone data.
* **The ground truth for "does it fit" is computed by a rule** (see 3.1); it measures "agreement with the human layout", not "fits in reality".
* **3DGS rendering quality was not evaluated.** WorldMirror and AnySplat were evaluated only on cameras and depth, because Gaussian rendering needs CUDA.
* **Only one M6 / 32 GB machine was tested.** Speeds on M1–M5, on 16 GB machines and on Intel / AMD servers were not tested; all latencies are for processing one photo set at a time at 518×336 resolution.

---

## Appendix A: Reproduction

```bash
scripts/setup.sh                                      # pins upstream commits, applies patches, creates the two Python environments
.tools/bin/python scripts/download_weights.py         # ~42 GB → ~/.cache/huggingface
.tools/bin/python scripts/download_benchmark_data.py  # ~88 GB → data/
scripts/run_benchmark.sh "8 4"                        # main benchmark, offline
scripts/run_followups.sh                              # SpatialLM evaluation → fit reliability → room size → speed/precision → end-to-end example
scripts/run_room_views.sh                             # overall scale with 8 / 16 / 32 photos (4.6)
scripts/run_mapa_rerun.sh                             # MapAnything re-run with photos only (corrected, 4.1) + intrinsics / field-of-view / speed comparisons
scripts/run_mapa_posed.sh                             # + ground-truth intrinsics and metric poses, simulating phone AR (end of 4.1)
scripts/run_mapa_16v.sh                               # 16 photos (ETH3D)
scripts/run_room_ar.sh                                # room size for 11 rooms + AR poses (4.6)
scripts/run_camscale.sh                               # measuring error after scaling to the AR camera positions (end of 4.1)
scripts/run_fov_crop.sh                               # field-of-view control experiment (4.2)
scripts/run_device_compare.sh                         # Mac GPU vs CPU only (4.5)
envs/spatiallm/bin/python scripts/eval_fit_scale.py   # effect of scale error on fit verdicts (6.4, simulation)
envs/mapa/bin/python scripts/make_figures.py          # all data figures in this write-up
envs/mapa/bin/python scripts/make_diagrams.py         # architecture diagram and evaluation flow diagram
envs/spatiallm/bin/python scripts/make_showcase_figures.py
```

All programs run in the foreground and exit when done; nothing is set to start at boot.

## Appendix B: Full data

* All tables (every model × every dataset × 4 / 8 photos, speed, SpatialLM, room size, fit check): [`results/tables.md`](../results/tables.md)
* Raw results, one line per photo set: [`results/dense_n_view/`](../results/dense_n_view) (`<model>/<n_photos>v/<dataset>_per_set.jsonl`)
* SpatialLM official evaluation output: [`results/spatiallm/`](../results/spatiallm); fit check: [`results/fit_eval/`](../results/fit_eval); room size: [`results/room_size/`](../results/room_size), [`results/room_size_views/`](../results/room_size_views)

## Appendix C: Data and acknowledgements

* ETH3D (Schöps et al., CVPR 2017), CC BY-NC-SA 4.0. The office example images and laser ground truth in this write-up come from ETH3D.
* ScanNet++ v2 (Yeshwanth et al., ICCV 2023), used only to compute metrics; this repo does not distribute any of its images or geometry.
* SpatialLM-Testset (manycore-research), CC BY-NC 4.0.
* MapAnything benchmark data and evaluation code (facebookresearch/map-anything), Apache-2.0.
