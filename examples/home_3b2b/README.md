# Example home (3 bedrooms, 2 bathrooms)

Input for `deploy/photos_to_plan.py`: one folder of photos per room, `ar.json` (intrinsics and AR poses of every photo), `floors.json` (floor height per room). `true_plan.json` is the exact plan, for comparison.

```bash
envs/mapa/bin/python deploy/photos_to_plan.py --home examples/home_3b2b --out outputs/example --recognize offline
```

The photos are **rendered**, not real, and the AR poses carry **simulated** tracking drift. This home was used while developing the method, so it is a demonstration, not a test.

**Credits.** Floor plan: Swiss Dwellings v3.0.0, Archilyse AG, [doi.org/10.5281/zenodo.7788422](https://doi.org/10.5281/zenodo.7788422), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); changes: spaces without a wall between them were merged, the home was furnished and rendered. Furniture, textures and lighting: [Poly Haven](https://polyhaven.com), CC0.
