Fit check vs human layout, 107 SpatialLM-Testset scenes x 5 items

| variant | runs | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' | free-run err (m, median) | floor-area err | ceiling err (m) |
|---|---|---|---|---|---|---|---|---|---|
| sample | 1 | 82.4% | 81.9% | 79.8% | 29.5% | 10.8% | 0.53 | 9.2% | 0.14 |
| greedy | 1 | 82.8% | 81.9% | 80.0% | 30.1% | 9.9% | 0.58 | 8.6% | 0.12 |

Per item (accuracy / majority baseline / balanced accuracy / false 'fits' / missed 'fits'):

| variant | item | true 'fits' share | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' |
|---|---|---|---|---|---|---|---|
| sample | sofa_3seat | 45% | 59.8% | 55.1% | 60.3% | 26/59 | 17/48 |
| sample | double_bed | 10% | 82.2% | 89.7% | 74.0% | 15/96 | 4/11 |
| sample | wardrobe | 82% | 87.9% | 82.2% | 78.2% | 7/19 | 6/88 |
| sample | desk | 89% | 86.9% | 88.8% | 70.8% | 6/12 | 8/95 |
| sample | bookcase | 93% | 95.3% | 93.5% | 77.6% | 3/7 | 2/100 |
| greedy | sofa_3seat | 45% | 60.7% | 55.1% | 60.9% | 24/59 | 18/48 |
| greedy | double_bed | 10% | 76.6% | 89.7% | 74.9% | 22/96 | 3/11 |
| greedy | wardrobe | 82% | 88.8% | 82.2% | 80.8% | 6/19 | 6/88 |
| greedy | desk | 89% | 90.7% | 88.8% | 80.2% | 4/12 | 6/95 |
| greedy | bookcase | 93% | 97.2% | 93.5% | 85.2% | 2/7 | 1/100 |
