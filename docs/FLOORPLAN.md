**English** | [简体中文](FLOORPLAN.zh-CN.md)

# From photos to a floor plan, without SpatialLM

Photograph each room with a phone inside one AR session and get a floor plan of the whole home: room outlines with wall lengths, doors, windows, areas, and which rooms a door connects. Tested on homes from studios to 5B3B, with L-shaped rooms, slanted walls and open-plan living areas. **Every part is licensed for commercial use.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-pipeline-dark.svg">
  <img src="figures/floorplan-pipeline.svg" alt="Pipeline: photos and AR poses, MapAnything-Apache depth, door and window recognition, alignment, outline by geometry, rooms joined into a home" width="100%">
</picture>

## Summary

@@SUMMARY@@

**Not proven yet:** real phones in real homes. The whole-home numbers come from real apartment layouts with *rendered* photos and *simulated* tracking drift. Real photos were tested only room by room. See [Limits](#limits).

## Try it

```bash
scripts/setup_floorplan.sh          # one environment + two models, about 6 GB; no sudo, nothing starts at boot
```

```bash
envs/mapa/bin/python deploy/photos_to_plan.py --home examples/home_3b2b --out outputs/example
```

This writes `plan.json` (rooms, walls, doors, windows, areas in meters) and `plan.svg` (the drawing). The example is a 3B2B home with rendered photos. `--recognize offline` is the default and sends nothing to the internet. `--recognize claude` uses Claude Haiku 5.5, which finds doors and windows better; it sends the photos to the Claude API and needs `ant auth login` or an API key.

## How it works

1. **Depth.** MapAnything-Apache turns every four photos into depth, while the user is still shooting.
2. **Alignment.** Each depth pixel is put on its true camera ray, using the phone's own lens data and AR pose. Overlapping photos then correct each other's scale and position, and the floor height reported by the AR session fixes the scale.
3. **Recognition.** A vision model boxes doors, windows and tall furniture in the photos. The boxes are cut with the measured walls, which gives their position and width in meters. Tall furniture is marked so that a wardrobe is not mistaken for a wall.
4. **Outline.** Looking from above, the program separates "inside" from "outside" with a minimum cut: it follows walls that were seen, closes gaps behind furniture, and prefers few corners. Walls can have any direction. This is plain geometry on the CPU, with no trained model and therefore no extra license.
5. **Home.** Rooms are joined in the AR frame. Drift between consecutive rooms is corrected with doors seen from both sides and wall thickness. If two rooms claim the same space, it goes to the room whose photos were taken there; two rooms joined by a wide opening are split along the wall line between them.
6. **Doubts are marked.** A door or window with little evidence, such as one seen in only two photos, gets `"confirm": true` in `plan.json` and a dashed outline in the drawing, so the app can ask the user about just those.
7. **Failures stay small.** A room that cannot be measured is left out and listed under `missing_rooms` with the reason, so the app can ask for its size. The rest of the home is still delivered.

### The one fix that mattered most

MapAnything-Apache accepts camera intrinsics as input, but on 67° photos (a phone's 1× camera) it ignored them. It predicted the rays of an 87° lens and depths 20–30% too short, which bends every room. **A plain gray border that widens each photo to about 87° fixes this**: the predicted focal length is then within 1% of the true one, and depth within a few percent. `deploy/recon.py --cameras` adds the border automatically. This corrects earlier advice in this repository, which said that passing the intrinsics was enough.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-real-photos-dark.svg">
  <img src="figures/floorplan-real-photos.svg" alt="Real photos of 10 laser-scanned rooms: accuracy after each step" width="100%">
</picture>

## Results on whole homes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-homes-dark.svg">
  <img src="figures/floorplan-homes.svg" alt="Computed plans of eight homes the method had never seen, with the true room outlines" width="100%">
</picture>

These eight homes were chosen and rendered after all tuning had ended, and scored **once** with frozen code. Recognition ran offline.

| Home | Rooms | Photos | Room overlap | Total floor area | Doors between rooms found |
|---|---|---|---|---|---|
| 2B1B, slanted walls | 5 | 52 | 83% | +0.3% | 4 of 4 |
| 2B1B | 6 | 60 | 92% | +1.1% | 5 of 5 |
| 3B2B | 8 | 83 | 91% | −2.4% | 6 of 7 |
| 3B2B | 6 | 67 | 87% | −1.2% | 4 of 5 |
| 3B2B | 8 | 84 | 87% | +5.4% | 5 of 8 |
| 4B3B | 9 | 90 | 92% | −0.5% | 7 of 8 |
| 4B3B, slanted walls | 8 | 88 | 90% | +0.9% | 7 of 7 |
| 4B3B | 10 | 102 | 82% | −4.5% | 7 of 10 |
| **All** | **60** | **626** | **88%** | **2.0% off on average** | **45 of 54** |

*Room overlap* is the shared area divided by the combined area of computed and true room, averaged over the rooms of a home. The whole home is aligned once, so a room in the wrong place counts as an error too.

* **Walls** are 5.6 cm off (median over rooms). Taken room by room, without errors of position in the home, it is 3.8 cm.
* **Living rooms, bedrooms and kitchens** reach 91% overlap, corridors 80%, bathrooms and storage rooms 83%. In a small room the same few centimeters weigh more.
* **Doors drawn with a solid line: 40 of 42 are right.** Dashed ones ("please confirm"): 26 of 47. Windows: 19 of 25 solid, 9 of 24 dashed.
* **Total area is more reliable than single rooms**, because errors cancel out: a home is 2.0% off on average, a single room 7.5%.

**Three held-out sets.** Each was scored once with the code of that moment; what it revealed was then fixed, and new homes were chosen for the next one. Only the last row describes the current program.

| Set | Homes | Room overlap | Total area error | Changed afterwards |
|---|---|---|---|---|
| 1 | 11 (87 rooms) | 84% | 2.5% | capture rule for small rooms, drift correction, wardrobes, doubtful doors marked |
| 2 | 9 (72 rooms) | 86% | 3.3% | wide openings, failure handling, scale guard for tiny rooms |
| **3** | **8 (60 rooms)** | **88%** | **2.0%** | nothing |

The sets differ in difficulty, so part of the increase is chance: set 3 happens to contain no closet under 1.3 m², and on such closets the program fails.

## Results on real data

**Real photos, laser-scanned rooms** (chart above). Ten rooms of ScanNet++, 20 photos each, cropped to a phone's 67° view: room overlap 0.94, walls off by 4.5 cm (median), floor area by 3.5%, ceiling height by 4 cm. Two caveats: the poses are the dataset's own, without phone drift, and MapAnything was trained on other rooms of the same dataset, so unfamiliar homes will be somewhat worse.

**Real apartments with an architect-grade reference.** Two apartments (18 rooms) scanned with a HoloLens 2 and modelled in BIM. These are point clouds, so they test steps 4 and 5 without the photos: room overlap 0.95, walls off by 2.0 cm (median), floor area by 1–2%. With a clean point cloud, the geometry is not the bottleneck; the depth from photos is.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-apartments-dark.svg">
  <img src="figures/floorplan-apartments.svg" alt="Two real apartments: computed plan against the BIM reference" width="100%">
</picture>

## Which model should recognize doors and windows?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-recognition-dark.svg">
  <img src="figures/floorplan-recognition.svg" alt="Room outline, door and window accuracy and cost for offline models and Claude Haiku, Sonnet and Opus" width="100%">
</picture>

* **Claude Haiku 5.5 is the best value**: about $0.02 per home, and within 4 points of Sonnet 5.6 and Opus 5.6, which cost 20 to 35 times as much. One photo per request, in parallel, is also the fastest way to ask: about 4 seconds.
* **Offline, Grounding DINO works and is free**, but it finds fewer doors and reports more false ones. At 416 px it is twice as fast as at its default size, with the same accuracy.
* **Room outlines hardly depend on this choice.** Without any recognition they were 2 points worse on these rooms, and no worse on unseen homes.

These are 33 development rooms. Haiku was not run on the held-out homes, so its advantage there is an expectation, not a measurement.

## Speed

@@SPEED@@

## How to photograph

The capture matters as much as the model, and the app can guide it:

* **One AR session for the whole home**, with a "next room" button. Do not restart it between rooms.
* **Normal rooms: hold the phone sideways, 10–20 photos**, walking along the walls with your back to the opposite wall. Capture every corner.
* **Small bathrooms and storage rooms (under about 6 m²): hold the phone upright and aim at the floor edge and the ceiling edge in turn.** On 13 such rooms this raised the overlap from 0.71 to 0.90 and cut the area error from 44% to 8%. In larger rooms the same style is worse (0.87 against 0.92), because each photo covers less wall.
* **Closets of 1–1.5 m²: let the user type in the size.** The phone is half a meter from every wall and sees almost nothing but blank surface. In our tests the program recognized rooms up to 1.1 m² as unmeasurable, but those of 1.1–1.5 m² came out 30–45% off without a warning.
* **One straight photo of every door.** Doors seen only at a shallow angle are the ones that get missed.
* **1× camera only.** Turn off the ultra-wide lens.

## Without AR

Photos and focal length alone are not enough. With rendered photos of 33 rooms:

| What the user provides | Rooms within 5% of the true area | Rooms more than 15% off |
|---|---|---|
| Photos only | 3 of 33 | 15 of 33 |
| Photos + exact ceiling height | 14 of 33 | 10 of 33 |

The rooms also cannot be joined into a home, because each one has its own coordinate system. AR stays a requirement.

## Compared with SpatialLM

On SpatialLM's own test set (bare point clouds from video, 77 rooms), SpatialLM is still better at outlines: 0.80 room overlap against 0.76 for this method, and 8.6% median area error against 14.6%. That data has neither photos nor camera positions, which this method relies on. The reason to prefer this method is the license: SpatialLM's weights are CC-BY-NC.

## Licenses

| Part | License | Note |
|---|---|---|
| MapAnything-Apache (code and weights) | Apache-2.0 | Its training data includes research datasets; see [PRODUCTION.md, section 6](PRODUCTION.md#6-licenses-what-can-be-used-commercially-and-the-risks) |
| DINOv2 (backbone code) | Apache-2.0 | |
| Grounding DINO base | Apache-2.0 | Offline recognition |
| Claude API | Commercial terms | Optional; photos of customers' homes leave your servers, so say so in the privacy notice |
| Outline, alignment and assembly (`deploy/`) | This repository | NumPy, SciPy, Shapely, OpenCV |

This is a technical summary, not legal advice.

**Data credits.** Layouts: Swiss Dwellings v3.0.0, Archilyse AG, [doi.org/10.5281/zenodo.7788422](https://doi.org/10.5281/zenodo.7788422), CC BY 4.0 (rooms without a wall between them merged, furnished, rendered). Real apartments: HoloLens 2 apartment dataset, [doi.org/10.5281/zenodo.24345251](https://doi.org/10.5281/zenodo.24345251), CC BY 4.0. Furniture, textures and lighting: [Poly Haven](https://polyhaven.com), CC0. ScanNet++ was used for local evaluation only; none of its images or geometry is in this repository.

## Limits

* **No phone was used.** The tracking drift is simulated: about 1% of the distance walked, plus slow turning. In homes of 4 bedrooms that moves rooms by 10–40 cm, and it is the main error there. How far a real iPhone or Android phone drifts has to be measured.
* **Rendered photos are cleaner than real ones**: no motion blur, no mirrors, no clutter on the floor, plain bathroom walls. Real homes will bring errors that are not visible here.
* **The floor height is simulated** with 1.5 cm error, as if the AR session had detected the floor plane in every room. The simulated scale error of the tracking (about 1%) is not included in it.
* **Very small rooms fail.** See the capture guide.
* **Swiss apartments only.** Houses with several floors, sloped ceilings, curved walls and split levels were not tested. Each floor would need its own session.
* **Doors are the weakest part offline.** Let the user confirm the dashed ones, and add or delete a door.
* **Offline, partition walls that end inside a room are unreliable.** On 16 seen homes, 14 of the 24 drawn were real; the rest were sides of furniture.
* **Outside walls are drawn 30 cm thick.** Photos from inside cannot measure that.
* **All parameters were tuned on homes from the same dataset** as the held-out ones (other buildings).

## Reproduce

```bash
envs/plan/bin/python -I scripts/sim_plans.py                                                            # pick layouts (needs Swiss Dwellings in data/)
envs/plan/bin/python -I scripts/sim_plans.py --final && envs/plan/bin/python -I scripts/sim_plans.py --check   # second and third held-out set
envs/blender/bin/python scripts/sim_render.py --small-upright 6                                         # render the photos
envs/mapa/bin/python scripts/recon_batch.py --jobs <jobs.json>                                          # reconstruct (scripts/sim_jobs.py writes the job list)
envs/detect/bin/python scripts/detect_local.py --split check                                            # doors and windows, offline
envs/plan/bin/python scripts/eval_homeplan.py --split check --detector gdino_s416                       # score whole homes
envs/plan/bin/python scripts/make_floorplan_figures.py                                                  # figures
```

Results as JSON: [`results/floorplan/`](../results/floorplan). Claude API spending for the comparison above: US$10.18.
