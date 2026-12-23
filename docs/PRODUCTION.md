**English** | [简体中文](PRODUCTION.zh-CN.md)

# From benchmark to product: model choice, licenses, phone AR and integration

> Written 2026-12-17. All numbers come from this repo's benchmarks on one Apple M6 / 32 GB Mac ([ARTICLE.md](ARTICLE.md)). **The phone AR data is simulated from the datasets' ground truth; no real phone capture has been tested yet.**
> Licenses were checked on 2026-12-17 against the official GitHub READMEs and Hugging Face model cards. This page is an engineering summary, not legal advice.

## Summary

* **New: photos → complete floor plan without SpatialLM**, for whole apartments (last test: 2 to 4 bedrooms), with models and libraries that may be used commercially: [FLOORPLAN.md](FLOORPLAN.md).
* **Default reconstruction model: MapAnything-Apache, with the phone's AR intrinsics and poses as input, then scaled to the AR camera positions.** Of the three candidates, it is the only one with an unambiguous commercial license, and the only one validated on whole rooms: on 11 laser-scanned rooms the median wall-length error is 4 cm.
* **DA3-Giant measures best on short 8-photo sets (2.5%) but is non-commercial.** Treat it as a reference for what is possible, not as a candidate.
* **DA3-Large is second-best on those sets (4.0%), but its license is in conflict**: the Hugging Face card says Apache-2.0, the official GitHub README says CC BY-NC 4.0. It also did worse than MapAnything-Apache on the only unseen whole room. Treat it as non-commercial until ByteDance confirms otherwise in writing.
* **SpatialLM (both versions) is non-commercial.** Room size and obstacles can come straight from the point cloud; doors and windows need another source.
* **Without AR, no model measures an unseen room well** (11–16% error). A user-entered wall height helps but is not good enough: 14 of 33 rooms within 5% of the true area (section 5).
* **`deploy/serve.py` is a local demo, not a product server.** It ignores AR input, has no layout or fit-check endpoint, no authentication and no job queue (section 7).

## 1. MapAnything-Apache vs DA3-Giant vs DA3-Large

| | **MapAnything-Apache** | DA3-Giant-1.1 | DA3-Large-1.1 |
|---|---|---|---|
| Weights license (official sources, 2026-12-17) | **Apache-2.0** (README and model card agree) | CC BY-NC 4.0 (both agree) | ⚠️ **Conflict**: model card Apache-2.0, GitHub README CC BY-NC 4.0 |
| Parameters | not stated in the README | 1.15 B | 0.35 B |
| Real-world scale on its own | ✅, but 15–16% off in unseen rooms | ❌ | ❌ |
| Takes AR intrinsics and poses as input | ✅ (used here) | ✅ according to its README ("pose conditioning"); **not tested here** | same as Giant |
| ETH3D indoor, 8 photos, photos only: pose AUC@5 / shape error | 21.2 / 7.6% | **74.9 / 1.6%** | 58.3 / 3.1% |
| Same sets, measuring error after scaling to the AR camera positions (95% CI over the 7 scenes) | 6.8% (4.2–10.1), with AR also as input | **2.5% (1.4–4.3)** | 4.0% (2.2–6.2) |
| ETH3D office, 16 photos all around the room (the only whole room no model has seen): length / width / ceiling error of the layout | **+4 / +9 / +7 cm** | not run | −19 / −4 / +27 cm |
| Same room: camera positions vs AR after alignment (RMS) | **0.5 cm** | not run | 5.2 cm |
| 11 laser-scanned rooms, 16 photos, with AR: median wall-length error | **4.2 cm** (max 25 cm) | not run | not run |
| ScanNet++ 124° ultra-wide → cropped to 85°: pose AUC@5 | 78.7 → 6.9 | 18.8 → 74.8 | 6.6 → 51.4 |
| Mac GPU, 8 photos: fp32 / bf16 | 5.4 s / **2.0–2.2 s** | 5.5 s / no speed-up | 4.2 s / no speed-up |
| Peak memory (fp32) | 10.9 GB | 14.5 GB | 10.8 GB |

DA3 was not run on the 11 rooms because 10 of them are ScanNet++ rooms shot at 124°, where every DA3 model collapses (section 2). That comparison would only measure the field of view, not the room.

**Why MapAnything-Apache is the default:**

1. **License.** It is the only one of the three whose official sources agree on a commercial license.
2. **Validated on whole rooms.** It has been checked against laser scans in 11 rooms, not only on short 8-photo sets. On the one unseen whole room it beats DA3-Large on length and on ceiling height.
3. **It uses what the phone knows.** It takes the AR intrinsics and poses as input, which fixes its camera positions (AUC 21 → 96 on ETH3D indoor). **Correction (2026-12-24): the intrinsics alone do not stop it from guessing the field of view.** On rendered 67° photos it still predicts about 87° and depths about 23% too short (on real ScanNet++ photos, which it was trained on, 6%). A gray border that widens the photo to the view it is used to fixes this; `recon.py --cameras` now adds it by default ([FLOORPLAN.md](FLOORPLAN.md#the-one-fix-that-mattered-most)). Its camera positions end up within 0.5 cm of the AR ones; DA3-Large's own estimates are 5.2 cm off.
4. **Speed.** bf16 makes it 2.7× faster on the Mac GPU with the same accuracy; DA3 gains nothing from bf16.

**What argues against it:** on the 8-photo sets, both DA3 models measure better, and that is not chance. DA3-Large beats MapAnything-Apache + AR in 5 of 7 scenes (difference −2.7 points, 95% CI −5.3 to −0.5); DA3-Giant beats it in 7 of 7. So if DA3-Large's license turns out to be Apache-2.0, test it on real phone captures with `scripts/field_test.py --model da3_large`, and also try DA3's own pose conditioning, which may combine both advantages.

## 2. Why DA3-Giant's error is low, and is it overfitting?

**Why it is low:**

* **After AR scaling, what is left is shape.** The AR camera positions supply the scale, so the remaining error comes from the shape of the reconstruction and the consistency of its camera trajectory. DA3-Giant has the most accurate shape of all 9 models tested (1.6%) and accurate poses (AUC@5 74.9). So the alignment to the AR camera positions is only 1.8% off in scale.
* **Size.** Giant and Large share the training recipe; Giant has 3.3× the parameters (1.15 B vs 0.35 B). Shape error 1.6% vs 3.1%, measuring error 2.5% vs 4.0%; Giant is better in 6 of 7 scenes.
* **Training data with many indoor scans.** According to the DA3 paper, its 22 training datasets include ARKitScenes, ScanNet++ (230 scenes), HyperSim, Aria Digital Twin, Aria Synthetic Environments, ReplicaVMAP and SceneNet RGB-D.
* **The test photos suit it.** ETH3D's 85° field of view is in the range DA3 handles well.

**Is it overfitting?** What the data says:

* **No data leakage.** The DA3 paper uses ETH3D for evaluation only, and the MapAnything paper holds it out too.
* **But ETH3D is one of DA3's own benchmarks.** Its authors made design and checkpoint choices while watching ETH3D numbers. A model can look best on the benchmarks its authors report without having trained on them. That is why tests on other captures matter.
* **The lead is consistent, but the sample is small.** DA3-Giant beats MapAnything-Apache + AR in all 7 indoor scenes (difference −4.3 points, 95% CI −6.0 to −2.8). That is 7 scenes × 5 sets, and the per-scene error ranges from 1.2% to 7.5%; one scene (relief_2) is the hardest for all three models.
* **The protocol is not a real capture.** Each set has 8 photos taken close together in one corner, so scale is estimated over a short camera baseline. In the one whole-room test (office, 16 photos), the ranking of DA3-Large and MapAnything-Apache flips. DA3-Giant has not been tested on a whole room.
* **It is sensitive to the camera, not to the scene.** On ScanNet++'s 124° ultra-wide photos DA3-Giant collapses (AUC@5 18.8), even though 230 ScanNet++ scenes are in its training data. Cropping the same photos to 85° brings it back to 74.8. So it has not memorised ScanNet++; it struggles outside the field of view it was trained on. A phone's 1× camera (about 70°) is narrower than ETH3D's 85° and has not been tested with DA3.
* **The clearer case of overfitting is MapAnything-Apache.** ScanNet++ v2 is one of only six datasets in its training set. It scores 78.7 on ScanNet++'s 124° camera, but 6.9 when the same photos are cropped to 85° and 21.2 on ETH3D: it has learned that camera. Giving it the real intrinsics and poses repairs the camera positions but not the depth: on rendered 67° photos it keeps predicting its familiar wide view. Pad the photos as well (section 1, reason 3).

**Conclusion:** DA3-Giant's lead on short sets is real, but it was measured on a protocol unlike a real capture, and the model is non-commercial anyway. Rankings should be settled with whole rooms shot on real phones (section 8).

## 3. AR as model input vs scaling afterwards

`deploy/recon.py --cameras ar_cameras.json` uses the AR data in up to two ways:

| | **AR as model input** (MapAnything only) | **Scaling afterwards** (any model) |
|---|---|---|
| What the model sees | Photos + intrinsics K + metric camera poses | Photos only |
| What the AR data corrects | Relative camera poses and most of the scale. Not reliably the field of view: on rendered 67° photos the Apache checkpoint ignored K unless the photo was padded | One global scale, rotation and translation, nothing else |
| Errors from the model's own pose mistakes | Removed: the poses come from AR | Kept: they distort the shape |
| Needs model support | Yes. MapAnything supports it; DA3 lists pose conditioning (not tested here) | No |
| What it is sensitive to | AR pose errors: the model trusts the poses it is given | Camera spread: photos taken close together give a noisy scale; it needs at least 3 photos, not all on one line |
| Measured here (simulated AR, ETH3D indoor, 8 photos) | MapAnything-Apache: pose AUC@5 21 → 96, shape error 7.6% → 3.3%, measuring error 16.1% → 7.7% | DA3-Giant 2.5%, DA3-Large 4.0%; MapAnything-Apache photos-only + scaling 14.5% |
| Whole room (office, 16 photos): camera positions vs AR | 0.5 cm | DA3-Large 5.2 cm |

* **Input alone is not enough.** Even with metric poses as input, MapAnything-Apache's depth does not fully follow their scale (7.3% scale error). So `recon.py` always does both for MapAnything: AR as input, then a similarity alignment of the camera centres (Umeyama) to the AR positions, which brings the error from 7.7% to 6.8%. Other models get only the second step.
* **Use the alignment as a quality check.** `meta.json` records `ar_alignment.scale_applied` and `ar_alignment.camera_centre_rms_m`. A large RMS (DA3-Large: 5.2 cm in the office) means the model's trajectory disagrees with the phone's. A threshold for rejecting a capture has not been calibrated yet.
* **Depth from the phone is not used yet.** LiDAR depth (ARKit `sceneDepth` on Pro iPhones) or the ARCore Depth API could be given to MapAnything as depth input. `recon.py` currently sets `ignore_depth_inputs=True`; untested.

## 4. iOS (ARKit) and Android (ARCore)

Nothing in this section has been run on a phone yet. The facts come from the platforms' documentation; re-check them for your target OS versions.

**What the app records for each photo:** the image exactly as it will be uploaded, the intrinsics K for those pixels, the camera-to-world pose in metres, the tracking state and a timestamp. `recon.py --cameras` takes a JSON keyed by file name:

```json
{
  "IMG_0001.jpg": {
    "K": [[1450.2, 0, 959.1], [0, 1450.2, 718.9], [0, 0, 1]],
    "cam2world": [[r00, r01, r02, tx], [r10, r11, r12, ty], [r20, r21, r22, tz], [0, 0, 0, 1]]
  }
}
```

`cam2world` uses OpenCV camera axes: x right, y down, z forward. ARKit's `ARCamera.transform` and ARCore's `Camera.getPose()` both use OpenGL-style camera axes (x right, y up, looking along −z), so convert with `cam2world_opencv = cam2world_platform · diag(1, −1, −1, 1)`.

**Pitfalls on both platforms:**

* **Keep pixels and K consistent.** Both platforms give intrinsics and poses for the unrotated sensor image (landscape), however the phone is held. Upload the image in that orientation with K unchanged. If you rotate, crop or resize the image, transform K the same way. `recon.py --cameras` reads pixels as stored and ignores the EXIF orientation flag (the photos-only path applies it), so do not rely on EXIF rotation.
* **One continuous session.** Only capture while tracking is normal (ARKit `trackingState == .normal`, ARCore `TrackingState.TRACKING`). If tracking is lost or relocalises, the world origin can jump: restart the capture.
* **Walk, don't spin.** Turning on the spot gives no camera baseline, and both the AR scale and the scaling step depend on it. Walk along the walls; 20–30 photos with half-frame overlap (see the write-up, 6.3).
* **The camera stream is enough.** The model works on images 518 pixels wide, so the AR camera frames are plenty. Higher-resolution stills only help when showing the photos or compositing furniture into them.
* **AR drift is real and unmeasured here.** It adds directly to the wall-length error. Measure it with a tape (section 8).

**iOS (ARKit):**

* `ARCamera.intrinsics` is given for `ARCamera.imageResolution`, the size of `ARFrame.capturedImage` (a YCbCr buffer in sensor orientation).
* `ARSession.captureHighResolutionFrame` (iOS 16 and later) returns a higher-resolution frame with its own camera, so use that frame's intrinsics with that image.
* World tracking runs on the 1× wide camera, which matches the "always use the 1× camera" advice.
* On LiDAR devices, Apple RoomPlan returns walls, doors and windows with dimensions. It is not open source, but it is an alternative to SpatialLM for doors and windows (section 6).

**Android (ARCore):**

* Use `Camera.getImageIntrinsics()` with the CPU image (`Frame.acquireCameraImage()`), not `getTextureIntrinsics()`, which describes the GPU texture. Both are unrotated.
* Use `Camera.getPose()` (the physical camera, at the centre of exposure), not `getDisplayOrientedPose()`, which is rotated for the screen by a multiple of 90°.
* The CPU image is small by default; pick a `CameraConfig` with a larger CPU image size via `Session.setCameraConfig`.
* ARCore only runs on certified devices with Google Play Services for AR: the device must have shipped with the Play Store and run Android 7.0 or newer (or the version on Google's device list). Phones without Google Play need another solution, for example Huawei AR Engine (not covered here).

## 5. Without AR: a user-entered wall height (tested: not good enough)

The idea: the user types the ceiling height, and the reconstruction is scaled so its floor-to-ceiling distance matches. It would work on any phone and with photos uploaded from anywhere.

**Tested on 2026-12-24** with rendered photos of 33 rooms, the EXIF focal length and the exact ceiling height: only 14 of 33 rooms came within 5% of the true floor area, and 10 were off by more than 15%, mostly small bathrooms and halls. Without the typed height it was 3 of 33. Rooms also cannot be joined into a home, because each one floats in its own coordinate frame. So AR stays a requirement ([FLOORPLAN.md](FLOORPLAN.md#without-ar)). The reasons, as listed before the test:

1. **The height error becomes the scale error.** A 10 cm mistake on a 2.6 m ceiling is 3.8%, which is 15 cm on a 4 m wall, three times the 5 cm clearance the fit check leaves at each end. Many people know their ceiling height only roughly.
2. **The ceiling has to be in the photos and reconstructed.** People photograph furniture and floors; ceilings are plain and often only partly captured. This repo's own ground truth hit this: on incompletely scanned ceilings, the estimated vertical tilted by up to 16° (write-up, 4.6).
3. **One number only fixes the scale, not the shape.** Without AR poses, MapAnything-Apache's shape error on unseen rooms is 7.6% (DA3-Large 3.1%). A perfect height cannot fix that.
4. **It calibrates the wrong axis.** The height fixes the vertical direction, but the fit check needs horizontal lengths. A model that misjudges the focal length stretches depth unevenly (MapAnything-Apache does this at narrow fields of view, section 2), so horizontal lengths can stay wrong.
5. **Rooms without one ceiling height:** sloped attic ceilings, beams, soffits, suspended ceilings, double-height rooms. "Wall height" is ambiguous there.
6. **Input mistakes:** centimetres vs metres, feet, floor-to-floor height instead of floor-to-ceiling.

If it is needed anyway:

* Ask for a **horizontal** length instead: one wall measured with a tape, or a door width.
* Pass the EXIF focal length as intrinsics, so the model does not have to guess it.
* Show the user the reconstructed dimensions to confirm, and answer "please check" when the free space is within 5% of what is needed.
* The test above used the exact height; a typed height that is a few percent off adds that error on top. The [write-up's 6.1 table](ARTICLE.md#61-recommended-pipeline) also lists "measure one known length" as the fallback without AR; that has not been tested either.

## 6. Licenses: what can be used commercially, and the risks

**By component** (official sources, checked 2026-12-17):

| Component | License | Commercial use |
|---|---|---|
| MapAnything-Apache | Apache-2.0 | ✅ (see the training-data risk below) |
| MapAnything | CC-BY-NC 4.0 | ❌ |
| DA3-Giant-1.1, DA3-Nested-Giant-Large-1.1 | CC BY-NC 4.0 | ❌ |
| **DA3-Large-1.1** (the version tested here) | ⚠️ Model card: Apache-2.0. GitHub README: CC BY-NC 4.0. The older DA3-Large is CC BY-NC 4.0 in both | **Treat as ❌ until confirmed in writing** |
| DA3-Base, DA3-Small, DA3Metric-Large, DA3Mono-Large | Apache 2.0 per the GitHub README | ✅ on paper; **not tested here** (Metric and Mono are single-image models) |
| VGGT-1B | CC-BY-NC | ❌. A separate commercial checkpoint exists; not tested here |
| Pi3 | BSD-2-Clause | ✅. Tested photos-only (AUC@5 46.7, shape 3.5%), not with AR scaling |
| AnySplat | MIT | ✅, but the weakest geometry of all 9 |
| HunyuanWorld-Mirror | Tencent Hunyuan Community License | Conditional: read its terms |
| SpatialLM 1.1 | Weights CC-BY-NC 4.0 (Sonata encoder); code Apache-2.0 | ❌ |
| SpatialLM 1.0 (Llama-1B, Qwen-0.5B) | Built on the SceneScript encoder, CC-BY-NC 4.0 | ❌ |
| three.js (3D view) | MIT | ✅ |
| ETH3D, ScanNet++ | Research / non-commercial terms | Evaluation and this repo's demos only, never in a product |
| This repo | No LICENSE file yet; patched upstream code keeps its upstream license | Decide before reuse |

**A combination that is commercially usable today, on paper:**

Phone AR capture → MapAnything-Apache with AR input and scaling → room size and obstacles from the point cloud → doors and windows from the user (tap on a photo), from Apple RoomPlan on LiDAR iPhones, or from a licensed SpatialLM → `deploy/fitcheck.py` → 3D view and photo composites (this repo's code, three.js).

The cost of leaving SpatialLM out: the fit check loses its second opinion. Using the point cloud alone, false "fits" drop to 10% but false "does not fit" rises to 28% (write-up, 4.8), so expect more "please check" answers.

**Risks:**

1. **DA3-Large's license conflict.** The two official sources disagree, and only the -1.1 checkpoint is affected (the older one is CC BY-NC in both). Get a written answer from the Depth Anything 3 team at ByteDance Seed before shipping it.
2. **Training data is a grey area.** Weights under Apache-2.0 were still trained on datasets with research-only terms.
   * MapAnything-Apache's six training datasets include ScanNet++ v2, whose own license is non-commercial. The MapAnything paper notes that ScanNet++'s terms allow training and releasing a model under a permissive license.
   * DA3's cards say "public academic datasets only"; its 22 training datasets include ScanNet++ as well.
   * Whether training on such data limits commercial use of the weights is not settled. Have it reviewed, and keep a record of which model, which revision and which license text you relied on.
3. **Licenses change.** DA3 replaced its checkpoints with -1.1 versions, and cards and READMEs get edited. Pin the exact Hugging Face revision and save the license text on the day you adopt a model. `scripts/setup.sh` pins the upstream code commits but not the weight revisions.
4. **Non-commercial models are one flag away.** `recon.py --model` accepts every model tested here, and `deploy/layout.py` defaults to SpatialLM. In production, allow-list the models, and check the `weights_license` that `recon.py` writes into `meta.json`.

## 7. App ↔ server integration, and what `serve.py` is missing

**Suggested flow:**

1. **App:** capture 20–30 photos inside an AR session with the 1× camera, walking around the room. Package the images, `ar_cameras.json` (section 4) and the device model.
2. **Upload** over HTTPS with authentication. The server stores the bundle and queues a job; the app gets a `room_id` at once.
3. **Worker** (a GPU machine or a Mac; about 10 GB of memory per job): `recon.py` (MapAnything-Apache + AR) → room size, obstacles and, if licensed, doors and windows → a viewer-ready scene file.
   Timings on this Mac: 8 photos about 7 s on the GPU (bf16), 26 photos about 17 s, 8 photos about 23 s on CPU only; loading the models takes about 11 s, so keep workers running.
4. **App** polls or gets a push notification when the room is ready.
5. **Product page:** `check_fit(room_id, L, W, H)` runs `fitcheck` on the stored room. It uses no model and runs on CPU, so it can answer for every product without reconstructing again.
6. **Display:** a web view loads the 3D view (`viewer/`) with the product's own 3D model scaled to its listed dimensions (see [VISUALIZATION.md](VISUALIZATION.md)).
7. **Agent:** expose the same steps as tools, for example `create_room`, `get_room`, `check_fit` and `get_view_url`, so the agent never runs a model in its own sandbox.

**What `deploy/serve.py` does today:** `GET /health`, and `POST /reconstruct` with 1–64 images, which returns a zip with `points.ply`, `cameras.json` and `meta.json`. It binds to 127.0.0.1 only, runs in the foreground, deletes uploads after each request and frees GPU memory between requests. It has had one smoke test (the ETH3D office, HTTP 200 in 5.3 s).

**What is missing:**

| Priority | Gap | Why it matters |
|---|---|---|
| Must | **AR input.** `/reconstruct` takes images only and never passes `--cameras` | Without AR the result is 11–16% off in unseen rooms (section 1) |
| Must | **Layout and fit-check endpoints** | They run in a second Python environment (`envs/spatiallm`), so they need their own worker or service |
| Must | **Asynchronous jobs and a queue** | A request blocks for 7–30 s. The handler is `async def` but runs the model directly, which blocks the event loop, so `/health` hangs during a job. Parallel requests compete for one GPU at about 10 GB each |
| Must | **Authentication, TLS and a public endpoint** | It binds to 127.0.0.1 on purpose; put it behind a gateway rather than opening the port |
| Must | **Upload limits and validation** | At most 64 images, but no limit on bytes or pixels per image (decompression bombs) |
| Must | **Privacy** | Photos of a home are personal data: consent, retention period, deletion on request, access logs |
| Should | **Viewer-ready output** | `scripts/make_visuals.py` builds the 3D view's data offline and only for the office demo |
| Should | **Quality gates in the response** | Return `camera_centre_rms_m`, the photo count and tracking warnings; reject or flag weak captures |
| Should | **Versioning** | Return the model, weight revision, license and pipeline version with every result |
| Should | **NVIDIA support** | `serve.py` picks the Mac GPU or the CPU only. `recon.py --device cuda` exists but has never run on an NVIDIA GPU |
| Should | **Errors, timeouts, logs and metrics** | Failures currently surface as a bare HTTP 500 |
| Should | **Packaging and tests** | No container image or Linux setup; `scripts/setup.sh` targets macOS. No automated tests |

## 8. What to test next

1. **Real phones:** 3–5 homes, both ARKit and ARCore, measured with a tape ([field_test_template.csv](field_test_template.csv), `scripts/field_test.py`). This is the only way to measure AR drift and phone photo quality, and to settle MapAnything-Apache vs DA3.
2. **DA3's own pose conditioning**, and the Apache-licensed DA3-Base / DA3-Small, on the same protocol.
3. **The wall-height idea, simulated** on the 11 laser-scanned rooms (section 5).
4. **A written answer on DA3-Large's license.**
5. **The `serve.py` gaps** marked "Must" above.
