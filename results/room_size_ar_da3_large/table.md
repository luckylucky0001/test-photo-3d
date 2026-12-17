Room size vs laser scan, 1 rooms (16 photos each + AR intrinsics and metric poses (ground truth), da3_large rescaled to the camera positions -> SpatialLM greedy)

| room | laser L x W, ceiling (m) | photo cloud L x W, ceiling | SpatialLM layout L x W, ceiling | camera scale |
|---|---|---|---|---|
| eth3d_office | 4.44 x 3.14, 3.99 | 4.44 x 3.27, 4.49 | 4.25 x 3.10, 4.26 | 1.000 |

| stage | side error median | side error max | sides within 5 cm | within 10 cm | ceiling error median |
|---|---|---|---|---|---|
| cloud | 6.8 cm (2.2%) | 13 cm | 50% | 50% | 49.8 cm |
| layout | 11.3 cm (2.7%) | 19 cm | 50% | 50% | 27.1 cm |

camera scale (predicted / true, from camera centres): median |error| 0.0%, max 0.0%, 100% of rooms within 3 %
