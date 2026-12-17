Room size vs laser scan, 11 rooms (16 photos each + AR intrinsics and metric poses (ground truth), MapAnything-Apache rescaled to the camera positions -> SpatialLM greedy)

| room | laser L x W, ceiling (m) | photo cloud L x W, ceiling | SpatialLM layout L x W, ceiling | camera scale |
|---|---|---|---|---|
| eth3d_office | 4.44 x 3.14, 3.99 | 4.65 x 3.33, 4.16 | 4.47 x 3.23, 4.06 | 1.000 |
| scannetppv2_0eba3981c9 | 7.79 x 7.78, 4.10 | 7.76 x 7.73, 4.09 | 7.65 x 7.62, 4.02 | 1.000 |
| scannetppv2_13b4efaf62 | 4.08 x 2.80, 2.47 | 3.86 x 2.82, 2.50 | 3.83 x 2.75, 2.50 | 1.000 |
| scannetppv2_1cbb105c6a | 3.76 x 3.46, 2.41 | 3.83 x 3.53, 2.48 | 3.75 x 3.50, 2.42 | 1.000 |
| scannetppv2_3c8d535d49 | 6.70 x 6.54, 2.68 | 6.68 x 6.55, 2.69 | 6.62 x 6.50, 2.64 | 1.000 |
| scannetppv2_413085a827 | 4.02 x 3.01, 2.44 | 3.85 x 3.03, 2.41 | 4.03 x 2.98, 2.42 | 1.000 |
| scannetppv2_696317583f | 2.49 x 2.29, 2.47 | 2.51 x 2.32, 2.49 | 2.45 x 2.30, 2.46 | 1.000 |
| scannetppv2_7c31a42404 | 3.10 x 2.95, 2.27 | 3.15 x 3.06, 2.29 | 3.08 x 2.95, 2.26 | 1.000 |
| scannetppv2_95b9971d01 | 3.55 x 2.32, 2.32 | 3.59 x 2.34, 2.35 | 3.55 x 2.25, 2.30 | 1.000 |
| scannetppv2_a4c043ac48 | 4.66 x 3.51, 2.75 | 4.85 x 3.59, 2.82 | 4.85 x 3.52, 2.78 | 1.000 |
| scannetppv2_cc5ea8026c | 2.87 x 1.89, 2.42 | 2.84 x 1.81, 2.40 | 2.75 x 1.75, 2.40 | 1.000 |

| stage | side error median | side error max | sides within 5 cm | within 10 cm | ceiling error median |
|---|---|---|---|---|---|
| cloud | 4.9 cm (1.6%) | 22 cm | 55% | 73% | 2.4 cm |
| layout | 4.2 cm (1.3%) | 25 cm | 59% | 73% | 2.3 cm |

camera scale (predicted / true, from camera centres): median |error| 0.0%, max 0.0%, 100% of rooms within 3 %
