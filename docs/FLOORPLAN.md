**English** | [简体中文](FLOORPLAN.zh-CN.md)

# From photos to a floor plan, without SpatialLM

Photograph each room with a phone inside one AR session and get a floor plan of the whole home: room outlines with wall lengths, doors, windows, areas, and which rooms a door connects. Tested on homes from studios to 5B3B, with L-shaped rooms, slanted walls and open-plan living areas. **The models and third-party libraries may be used commercially; this repository's own code has no license file yet** (see [Licenses](#licenses)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-pipeline-dark.svg">
  <img src="figures/floorplan-pipeline.svg" alt="Pipeline: photos and AR poses, MapAnything-Apache depth, door and window recognition, alignment, outline by geometry, rooms joined into a home" width="100%">
</picture>

## Summary

| Question | Answer |
|---|---|
| **How accurate?** | On 13 unseen homes from 2B1B to 4B3B (104 rooms): computed and true rooms overlap by **87%**, walls are off by 5.3 cm (median), total floor area by **2.4%** (average; 7.5% at worst) |
| **Doors and windows?** | On the 5 newest homes, the only ones the current door and window rules had not seen: 32 of 40 doors between rooms found, 6 false connections. Of all 61 doors drawn, 41 are right: 22 of the 24 solid ones, but only 19 of the 37 dashed ones ("please confirm"). Windows are weaker: 16 of 32 found, and 6 of the 22 drawn are wrong. The app should let the user correct both |
| **How long does the user wait?** | **about 3 s** after the last photo on one Mac, upload time not included, if photos are processed while the user is shooting (four homes, one run each); 24–85 s if everything is sent at the end |
| **What does it cost?** | No fee per plan when run offline. With Claude Haiku 5.5 instead of the offline recognizer, about US$0.02 per home; it found more doors and windows on the development rooms and was not run on the unseen homes |
| **Which homes?** | Straight-walled apartments on one floor, including L-shaped rooms, slanted walls and open-plan areas. Last two tests: 2 to 4 bedrooms. Earlier versions were also tested on two studios, one 1-bedroom and one 5-bedroom home (5B3B: 80% overlap) |
| **What does the phone need?** | AR tracking (ARKit or ARCore). No LiDAR |
| **Commercial use?** | The models and third-party libraries allow it. Three caveats: this repository has no license file yet, one library is GPL, and the model's training data includes research datasets. See [Licenses](#licenses) |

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
3. **Recognition.** A vision model boxes doors, windows and tall furniture in the photos. The boxes are cut with the measured walls, which gives their position and width in meters. Tall furniture is marked so that a wardrobe is not mistaken for a wall. Depth then checks every opening, after the photos that show it have been combined: a window has to lie at least 4 cm behind the wall surface, otherwise it is taken for a picture or a mirror. A "door" that stands 40 cm or more in front of the wall is usually a wardrobe, so it counts only if the next room shows a door there too. Where the wall around the box has no usable depth, a window is dropped, and a door is kept but marked as doubtful unless both rooms show it.
4. **Outline.** Looking from above, the program separates "inside" from "outside" with a minimum cut: it follows walls that were seen, closes gaps behind furniture, and prefers few corners. Walls can have any direction. This is plain geometry on the CPU, with no trained model and therefore no extra license.
5. **Home.** Rooms are joined in the AR frame. Drift between consecutive rooms is corrected with doors seen from both sides and wall thickness. If two rooms claim the same space, it goes to the room whose photos were taken there; two rooms joined by a wide opening are split along the wall line between them.
6. **Doubts are marked.** A door or window with little evidence, such as one seen in only two photos, gets `"confirm": true` in `plan.json` and a dashed outline in the drawing, so the app can ask the user about just those. A room under 5 m² whose ceiling is in no photo gets `"check_size": true` and a question mark behind its area: hold the phone upright and photograph it again, or check it with a tape.
7. **Failures stay small.** A room that cannot be measured is left out and listed under `missing_rooms` with the reason, so the app can ask for its size. The rest of the home is still delivered.

### The one fix that mattered most

MapAnything-Apache accepts camera intrinsics as input, but on our rendered 67° photos (a phone's 1× camera) it ignored them. It predicted the rays of an 87–88° lens and depths about 23% too short, which bends every room. **A plain gray border that widens each photo to about 87° fixes this**: the predicted focal length is then 2–3% short and the depth right to about 1% (medians), and step 2 uses the phone's true rays anyway. On the real photos of ScanNet++ the effect was much smaller (depth 6% too short without the border), probably because the model was trained on that dataset; the border still raised room overlap there from 0.88 to 0.91. `deploy/recon.py --cameras` adds the border automatically. This corrects earlier advice in this repository, which said that passing the intrinsics was enough.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-real-photos-dark.svg">
  <img src="figures/floorplan-real-photos.svg" alt="Real photos of 10 laser-scanned rooms: accuracy after each step" width="100%">
</picture>

## Results on whole homes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-homes-dark.svg">
  <img src="figures/floorplan-homes.svg" alt="Computed plans of thirteen homes the method had never seen, with the true room outlines" width="100%">
</picture>

These thirteen homes were drawn at random (fixed seeds) from buildings not used before, in two sets: first eight, then five more (marked "new"). Each set was scored **once**, after the code was frozen. Between the two sets only the handling of doors and windows changed, apart from the grouping of photos in live use, which scoring does not touch. The room outlines of the first eight are identical with both versions, so the outline numbers below combine both sets. Recognition ran offline.

| Home | Rooms | Photos | Room overlap | Total floor area | Doors between rooms found |
|---|---|---|---|---|---|
| 2B1B, slanted walls | 5 | 52 | 83% | +0.3% | 4 of 4 |
| 2B1B | 6 | 60 | 92% | +1.1% | 5 of 5 |
| 3B2B | 8 | 83 | 91% | −2.4% | 6 of 7 |
| 3B2B | 6 | 67 | 87% | −1.2% | 4 of 5 |
| 3B2B | 8 | 84 | 87% | +5.4% | 4 of 8 |
| 4B3B | 9 | 90 | 92% | −0.5% | 6 of 8 |
| 4B3B, slanted walls | 8 | 88 | 90% | +0.9% | 7 of 7 |
| 4B3B | 10 | 102 | 82% | −4.5% | 6 of 10 |
| 2B1B, new | 5 | 55 | 90% | −0.1% | 3 of 4 |
| 3B2B, new | 9 | 93 | 86% | +7.5% | 6 of 8 |
| 3B2B, new | 9 | 85 | 81% | −2.9% | 7 of 8 |
| 4B3B, new | 8 | 87 | 89% | +3.8% | 3 of 7 |
| 4B3B, new | 13 | 123 | 87% | +0.1% | 13 of 13 |
| **All** | **104** | **1,069** | **87%** | **2.4% off on average** | see below |

The door column shows the current program. Its rules had already seen the first eight homes, so only the new rows are an unseen test: **32 of 40**. The first eight reach 42 of 54 now; in their one unseen test, with the earlier rules, it was 45 of 54.

*Room overlap* is the shared area divided by the combined area of computed and true room, averaged over the rooms of a home. The whole home is aligned once, so a room in the wrong place counts as an error too.

* **Walls** are 5.3 cm off (median over rooms). Taken room by room, without errors of position in the home, it is 3.9 cm.
* **Living rooms, bedrooms and kitchens** reach 91% overlap, corridors 85%, bathrooms and storage rooms 81%. In a small room the same few centimeters weigh more. One storage room of 2.2 m² could not be measured; it counts as 0% overlap and as missing area.
* **Total area is more reliable than single rooms**, because errors cancel out: a home is 2.4% off on average, a single room 7.6%. Large rooms can fail too: in the home that is 7.5% off, a living room of 33 m² came out about 31% too large.
* **Doors and windows are judged on the five new homes only**, because the current rules were chosen on 33 earlier homes that include the first eight. Solid doors: 22 of 24 right. Dashed ones ("please confirm"): 19 of 37. Windows: 10 of 12 solid, 6 of 10 dashed. 12 of 53 doors and 16 of 32 windows were missed.

**What the depth check changed.** The previous program was scored on the same five new homes. The check makes the drawing more trustworthy, not more complete:

| Five new homes | Before | With the depth check |
|---|---|---|
| Wrong windows drawn | 12 | **6** |
| Real windows found | **19 of 32** | 16 of 32 |
| Solid doors that are right | 24 of 30 | **22 of 24** |
| Real doors found | 41 of 53 | 41 of 53 |
| False connections between rooms | 8 | **6** |

On the 33 homes used to choose the rules the gain looked larger: 74% of the drawn windows were right instead of 53%, and 55% of the real ones were found instead of 58%. The combined score (F1) for windows rose there from 0.55 to 0.64, but stayed level on the new homes (0.60 and 0.59). With 32 windows, either figure is uncertain. The check also costs some doors on those 33 homes: 260 of 352 real doors found instead of 268, and 188 of 231 doors between rooms instead of 191. In return, 172 of 185 solid doors are right instead of 184 of 209, and false connections fell from 31 to 17.

**Four held-out sets.** Each was scored once with the code of that moment; what it revealed was then fixed, and new homes were chosen for the next one. Only the last row describes the current program.

| Set | Homes | Room overlap | Total area error | Changed afterwards |
|---|---|---|---|---|
| 1 | 11 (87 rooms) | 84% | 2.5% | capture rule for small rooms, drift correction, wardrobes, doubtful doors marked |
| 2 | 9 (72 rooms) | 86% | 3.3% | wide openings, failure handling, scale guard for tiny rooms |
| 3 | 8 (60 rooms) | 88% | 2.0% | two small fixes, then the depth check for doors and windows; the outlines stayed the same |
| **4** | **5 (44 rooms)** | **87%** | **2.9%** | nothing; this is the current program |

The sets differ in difficulty, so differences of a few points are partly chance: sets 3 and 4 happen to contain no closet under 1.3 m², and on such closets the program fails.

## Results on real data

**Real photos, laser-scanned rooms** (chart above). Ten rooms of ScanNet++, 20 photos each, cropped to a phone's 67° view: mean room overlap 0.93, walls off by 4.5 cm (median), floor area by 3.5% (mean), ceiling height by 6.6 cm (mean; median 3.8 cm). Two caveats: the poses are the dataset's own, without phone drift, and MapAnything was trained on other rooms of the same dataset, so unfamiliar homes will be somewhat worse. The depth check for windows and doors rejected nothing there that the laser scan labels as a door or window, but the program saw only five windows in these rooms, so this says little.

**Real apartments with an architect-grade reference.** Two apartments (18 rooms) scanned with a HoloLens 2 and modelled in BIM. These are point clouds, so they test steps 4 and 5 without the photos: mean room overlap 0.94, walls off by 2.0 cm (median), the floor area of a room by 3.7% (mean) and of a whole apartment by 1–2%. With a clean point cloud, the geometry is not the bottleneck; the depth from photos is.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-apartments-dark.svg">
  <img src="figures/floorplan-apartments.svg" alt="Two real apartments: computed plan against the BIM reference" width="100%">
</picture>

## Which model should recognize doors and windows?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-recognition-dark.svg">
  <img src="figures/floorplan-recognition.svg" alt="Room outline, door and window accuracy and cost for offline models and Claude Haiku, Sonnet and Opus" width="100%">
</picture>

* **Claude Haiku 5.5 is the best value**: about $0.02 per home, and within 4 points of Sonnet 5.6 and Opus 5.6, which cost about 20 to 35 times as much. One photo per request, in parallel, is also the fastest way to ask: about 4 seconds.
* **Offline, Grounding DINO works and is free**, but it finds fewer doors and reports more false ones. At 416 px it is twice as fast as at its default size, with the same accuracy.
* **Room outlines hardly depend on this choice.** Without any recognition they were about 2 to 3 points worse on these rooms and on held-out sets 1 and 4, and within half a point on sets 2 and 3.

These are 33 development rooms, scored with the current program on the stored answers of each model. Haiku was not run on the held-out homes, so its advantage there is an expectation, not a measurement.

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floorplan-wait-dark.svg">
  <img src="figures/floorplan-wait.svg" alt="Waiting time after the last photo for homes from 1B1B to 4B3B: processed while shooting against processed afterwards" width="100%">
</picture>

The app should upload each photo as it is taken. The server then works while the user walks through the home, and only the last room is left at the end.

| Home | Rooms | Photos | Shooting | **Wait, processed while shooting** | Wait, everything sent at the end |
|---|---|---|---|---|---|
| 1B1B | 3 | 36 | 1:47 | **2.6 s** | 24 s |
| 2B1B | 6 | 58 | 3:07 | **3.0 s** | 38 s |
| 3B2B | 9 | 89 | 4:49 | **2.5 s** | 60 s |
| 4B3B | 13 | 133 | 7:13 | **2.7 s** | 85 s |

* Measured once per home on one Apple M6 Mac (32 GB), offline, just before the last small fixes to photo grouping and door joining; the photo groups of these four homes are the same with the fixes, and the depth check added later costs no measurable time (18 rooms, old and new program one after the other: 1.0 s of computing per room both times). The machine was not completely idle. Shooting was simulated at one photo every 2.5 s plus 8 s of walking between rooms. Time for uploading is not included. The floor height was entered as 0, the true value, in these runs. One closet in the 3B2B home (1.0 m²) and one in the 4B3B home (1.1 m²) were reported as unmeasurable; in the scoring runs, where the floor height has a simulated error, the second one was measured, but 46% too large.
* **On the CPU alone the server falls behind**: the 2B1B home took 14 s after the last photo instead of 3.0 s. Larger homes were not measured on the CPU. Use a GPU for waits of a few seconds.
* Loading the models takes about 15 s, once, when the server starts.
* One Mac serves one user at a time at this speed. Several users at once, NVIDIA GPUs and cloud costs were not measured.

## Same photos, same plan?

Yes, as long as the photos arrive in the same order. Tested on the 3B2B example (8 rooms, offline recognition, Mac GPU):

| Test | Result |
|---|---|
| Same photos, 6 runs | **Identical every time**: walls, doors, windows and areas |
| Same photos, order within each room shuffled, 3 runs | Total area 81.4–83.5 m² instead of 83.9 m² (true: 83.7 m²). Rooms above 10 m² change by up to about 5%, the hall (7.9 m²) by up to 13%, the small bathrooms by up to 26%. The number of doors and windows drawn changes by up to two each |
| Photos only (no AR), 33 rooms, 2 runs | The point clouds are identical in all 33 rooms |

* **Why the order matters:** photos are reconstructed in groups of four in the order they arrive. Neighboring photos see the same walls; a shuffled group may not. The shuffled plans were not all worse (room overlap 0.89 to 0.92, 0.91 in order), but the worst single room was: 32% off instead of 9%.
* **So the app should number the photos and send them in the order they were taken**, also when uploads finish out of order.
* **Repeatable is not the same as accurate.** The same photos always give the same errors. New photos of the same home give a slightly different plan.
* **Not tested:** repeated runs with Claude Haiku, whose answers can vary between calls (this can change doors and windows, and slightly the outline), and whether a different machine or GPU gives exactly the same numbers.

## How to photograph

The capture matters as much as the model, and the app can guide it:

* **One AR session for the whole home**, with a "next room" button. Do not restart it between rooms.
* **Normal rooms: hold the phone sideways, 10–20 photos**, walking along the walls with your back to the wall next to you, so that each photo looks across the room. Capture every corner.
* **Small bathrooms and storage rooms (under about 6 m²): hold the phone upright and aim at the floor edge and the ceiling edge in turn.** On the 13 rooms that led to this rule (geometry only, groups of four photos) it raised the overlap from 0.67 to 0.87 and cut the median area error from 24% to 9%. New small rooms photographed this way reached 0.81 (second held-out set), 0.88 (third) and 0.81 (fourth, with one failed room counted as 0). All overlaps in this paragraph compare each room on its own; with its position in the assembled home included, as in the results above, the last three are 0.76, 0.83 and 0.79. In rooms above 6 m² the same style is worse (0.87 against 0.93), because each photo covers less wall.
* **Closets of 1–1.5 m²: let the user type in the size.** The phone is half a meter from every wall and sees almost nothing but blank surface. In the scoring runs the program now reports the three smallest rooms (0.66–1.06 m²) as unmeasurable; that check was added because of them. In the fourth set it reported one new room, a storage room of 2.2 m². The limit is not sharp: depending on a floor height error of 4 cm, a 1.13 m² closet is either reported as unmeasurable or drawn 46% too large without a warning. Of four rooms of 1.1–1.5 m², three came out 29–46% off without a warning, and so did one bathroom of 2.5 m² (30%). In the fourth set, two storage rooms of 1.5 m² were about 8% off or less, but a 1.7 m² bathroom came out 46% too small, and a 5.2 m² corridor 62% too large on its own (21% in the assembled home); neither was flagged in that run.
* **When the ceiling is in no photo, the program now says so** (`check_size`). On the 33 earlier homes this marks 31 of 250 measured rooms: they are 17.9% off on average, the others 5.7%, and 13 of the 29 rooms that are more than 15% off are among them. On the five new homes it marks one of 43, the bathroom that came out 47% too small. This rule was picked after looking at those five homes, so it still needs an unseen test. A broader rule that also marked every room under 3 m² was tried first and dropped: on the new homes 7 of its 8 marks were on rooms within 15%. **Errors in larger rooms are not detected**; none of the signals tried predicts them reliably. Let the user check the size of every very small room.
* **One straight photo of every door.** Doors seen only at a shallow angle are the ones that get missed.
* **1× camera only.** Turn off the ultra-wide lens.

## Without AR

Photos and focal length alone are not enough. With rendered photos of 33 rooms (16.5 m² on average), recognition by Claude Haiku:

| What the user provides | Area error, average | Median | Worst | Rooms within 5% | Rooms more than 15% off |
|---|---|---|---|---|---|
| Photos only | 20.6% | 10.9% | −63% to +77% | 3 of 33 | 15 of 33 |
| Photos + ceiling height (1.5 cm error) | 21.4% | 6.6% | −39% to +167% | 14 of 33 | 10 of 33 |
| **Photos + AR, same rooms** | **4.9%** | **2.9%** | −18% to +11% | **24 of 33** | 2 of 33 |

Without AR some rooms come out too large and others too small. All 33 together are only 1.6% off because the errors cancel out; that says nothing about a single room.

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
| Outline, alignment and assembly (`deploy/`) | No license file yet | Uses NumPy, SciPy, Shapely, OpenCV |
| plyfile (loaded by MapAnything) | GPL-3.0 | Commercial use on your own server is fine; if you distribute the program, the GPL terms apply |

This is a technical summary, not legal advice.

**Data credits.** Layouts: Swiss Dwellings v3.0.0, Archilyse AG, [doi.org/10.5281/zenodo.7788422](https://doi.org/10.5281/zenodo.7788422), CC BY 4.0 (rooms without a wall between them merged, furnished, rendered). Real apartments: HoloLens 2 apartment dataset, [doi.org/10.5281/zenodo.24345251](https://doi.org/10.5281/zenodo.24345251), CC BY 4.0. Furniture, textures and lighting: [Poly Haven](https://polyhaven.com), CC0. ScanNet++ was used for local evaluation only; none of its images or geometry is in this repository.

## Limits

* **No phone was used.** The tracking drift is simulated: about 1% of the distance walked, plus slow turning. In homes of 4 bedrooms that moves rooms by 10–40 cm, and it is the main error there. How far a real iPhone or Android phone drifts has to be measured.
* **Rendered photos are cleaner than real ones**: no motion blur, no mirrors, no clutter on the floor, plain bathroom walls. Real homes will bring errors that are not visible here.
* **The floor height is simulated** with 1.5 cm error, as if the AR session had detected the floor plane in every room. The simulated scale error of the tracking (0.5%, one standard deviation) is not included in it.
* **Very small rooms fail.** See the capture guide.
* **Swiss apartments only.** Houses with several floors, sloped ceilings, curved walls and split levels were not tested. Each floor would need its own session.
* **Windows are the weakest part offline, then doors.** In the last test 16 of 32 windows were found and 6 of the 22 drawn were wrong, 2 of them with a solid line. Let the user confirm the dashed openings, and add or delete doors and windows.
* **The depth check assumes that windows are set back at least 4 cm.** In the rendered homes the glass lies about 17 cm behind the wall surface (median; about 3% of the windows are under 4 cm), and the program measured about 14 cm. Windows that are flush with the wall, or hidden by a closed blind or curtain in front of it, may be left out.
* **Offline, partition walls that end inside a room are unreliable.** On 16 seen homes, 14 of the 24 drawn were real; the rest were sides of furniture.
* **Outside walls are drawn 30 cm thick.** Photos from inside cannot measure that.
* **All parameters were tuned on homes from the same dataset** as the held-out ones (other buildings).

## Reproduce

[`scripts/reproduce_floorplan.sh`](../scripts/reproduce_floorplan.sh) contains every step for the fourth held-out set: environments, furniture and textures (CC0), layouts, rendering, reconstruction in groups of four, recognition, scoring and the figure of the homes. The other figures are drawn from the results stored in the repository. It needs `scripts/setup_floorplan.sh` and the Swiss Dwellings dataset first, and rendering takes hours. The steps were run one by one for this report, not yet as one script.

Results as JSON: [`results/floorplan/`](../results/floorplan). Claude API spending for the comparison above: US$10.18.
