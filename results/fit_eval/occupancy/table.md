Fit check vs human layout, 77 SpatialLM-Testset scenes x 5 items, obstacles from different sources

| variant | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' | free-run err (m, median) |
|---|---|---|---|---|---|---|
| spatiallm | 82.6% | 82.9% | 79.5% | 30.9% | 10.0% | 0.62 |
| occupancy | 78.2% | 82.9% | 80.8% | 10.3% | 28.1% | 0.61 |
| union | 75.8% | 82.9% | 79.7% | 7.4% | 33.3% | 0.70 |
| gt_walls+occupancy | 80.0% | 82.9% | 82.5% | 8.8% | 26.1% | 0.41 |

Two opinions (answer only when spatiallm and occupancy agree): confident on 75.8% of (room, item) pairs; accuracy there 90.1%, false 'fits' there 10.8%, missed 'fits' there 9.5%; the rest is 'please check'.

| variant | item | accuracy | balanced acc. | false 'fits' | missed 'fits' |
|---|---|---|---|---|---|
| spatiallm | sofa_3seat | 61.0% | 61.0% | 15/40 | 15/37 |
| spatiallm | double_bed | 74.0% | 76.8% | 19/72 | 1/5 |
| spatiallm | wardrobe | 88.3% | 79.5% | 4/12 | 5/65 |
| spatiallm | desk | 90.9% | 80.4% | 3/9 | 4/68 |
| spatiallm | bookcase | 98.7% | 83.3% | 1/3 | 0/74 |
| occupancy | sofa_3seat | 67.5% | 66.7% | 5/40 | 20/37 |
| occupancy | double_bed | 92.2% | 49.3% | 1/72 | 5/5 |
| occupancy | wardrobe | 66.2% | 66.4% | 4/12 | 22/65 |
| occupancy | desk | 72.7% | 74.9% | 2/9 | 19/68 |
| occupancy | bookcase | 92.2% | 64.0% | 2/3 | 4/74 |
| union | sofa_3seat | 62.3% | 61.2% | 4/40 | 25/37 |
| union | double_bed | 92.2% | 49.3% | 1/72 | 5/5 |
| union | wardrobe | 67.5% | 74.0% | 2/12 | 23/65 |
| union | desk | 70.1% | 73.4% | 2/9 | 21/68 |
| union | bookcase | 87.0% | 77.3% | 1/3 | 9/74 |
| gt_walls+occupancy | sofa_3seat | 71.4% | 70.5% | 2/40 | 20/37 |
| gt_walls+occupancy | double_bed | 93.5% | 59.3% | 1/72 | 4/5 |
| gt_walls+occupancy | wardrobe | 68.8% | 67.9% | 4/12 | 20/65 |
| gt_walls+occupancy | desk | 71.4% | 69.4% | 3/9 | 19/68 |
| gt_walls+occupancy | bookcase | 94.8% | 65.3% | 2/3 | 2/74 |
