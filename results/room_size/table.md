Room size vs laser scan, 11 rooms (16 photos each, MapAnything-Apache -> SpatialLM greedy)

| room | laser L x W, ceiling (m) | photo cloud L x W, ceiling | SpatialLM layout L x W, ceiling | camera scale |
|---|---|---|---|---|
| eth3d_office | 4.44 x 3.14, 3.99 | 4.85 x 3.46, 4.29 | 4.38 x 3.33, 4.12 | 1.001 |
| scannetppv2_0eba3981c9 | 7.79 x 7.78, 4.10 | 7.26 x 7.22, 3.89 | 7.28 x 7.12, 3.82 | 0.928 |
| scannetppv2_13b4efaf62 | 4.08 x 2.80, 2.47 | 3.89 x 2.84, 2.51 | 3.83 x 2.80, 2.54 | 1.009 |
| scannetppv2_1cbb105c6a | 3.76 x 3.46, 2.41 | 3.90 x 3.58, 2.50 | 3.88 x 3.55, 2.46 | 1.028 |
| scannetppv2_3c8d535d49 | 6.70 x 6.54, 2.68 | 6.60 x 6.45, 2.66 | 6.55 x 6.25, 2.66 | 0.986 |
| scannetppv2_413085a827 | 4.02 x 3.01, 2.44 | 3.87 x 3.07, 2.46 | 4.08 x 3.02, 2.44 | 1.012 |
| scannetppv2_696317583f | 2.49 x 2.29, 2.47 | 2.55 x 2.36, 2.52 | 2.30 x 2.30, 2.48 | 1.030 |
| scannetppv2_7c31a42404 | 3.10 x 2.95, 2.27 | 3.30 x 3.20, 2.40 | 3.25 x 3.10, 2.36 | 1.067 |
| scannetppv2_95b9971d01 | 3.55 x 2.32, 2.32 | 3.63 x 2.38, 2.35 | 3.60 x 2.38, 2.34 | 1.026 |
| scannetppv2_a4c043ac48 | 4.66 x 3.51, 2.75 | 5.09 x 3.71, 2.88 | 5.08 x 3.65, 3.10 | 1.219 |
| scannetppv2_cc5ea8026c | 2.87 x 1.89, 2.42 | 2.78 x 1.81, 2.38 | 2.73 x 1.77, 2.40 | 0.986 |

| stage | side error median | side error max | sides within 5 cm | within 10 cm | ceiling error median |
|---|---|---|---|---|---|
| cloud | 13.4 cm (3.7%) | 56 cm | 5% | 45% | 4.7 cm |
| layout | 14.0 cm (4.1%) | 65 cm | 14% | 36% | 4.7 cm |

camera scale (predicted / true, from camera centres): median |error| 2.6%, max 21.9%, 64% of rooms within 3 %
