Fit check vs human layout, 50 SpatialLM-Testset scenes x 5 items

| variant | runs | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' | free-run err (m, median) | floor-area err | ceiling err (m) |
|---|---|---|---|---|---|---|---|---|---|
| sample | 1 | 82.8% | 83.2% | 80.8% | 25.6% | 12.8% | 0.53 | 9.2% | 0.14 |
| greedy | 1 | 81.2% | 83.2% | 78.8% | 29.1% | 13.4% | 0.60 | 8.1% | 0.11 |
| vote5 | 5 | 81.2% | 83.2% | 79.0% | 27.9% | 14.0% | 0.62 | 7.6% | 0.11 |

Per item (accuracy / majority baseline / balanced accuracy / false 'fits' / missed 'fits'):

| variant | item | true 'fits' share | accuracy | majority baseline | balanced acc. | false 'fits' | missed 'fits' |
|---|---|---|---|---|---|---|---|
| sample | sofa_3seat | 42% | 64.0% | 58.0% | 64.4% | 11/29 | 7/21 |
| sample | double_bed | 14% | 82.0% | 86.0% | 77.6% | 7/43 | 2/7 |
| sample | wardrobe | 86% | 86.0% | 86.0% | 79.9% | 2/7 | 5/43 |
| sample | desk | 94% | 86.0% | 94.0% | 77.0% | 1/3 | 6/47 |
| sample | bookcase | 92% | 96.0% | 92.0% | 86.4% | 1/4 | 1/46 |
| greedy | sofa_3seat | 42% | 60.0% | 58.0% | 60.3% | 12/29 | 8/21 |
| greedy | double_bed | 14% | 76.0% | 86.0% | 68.1% | 9/43 | 3/7 |
| greedy | wardrobe | 86% | 86.0% | 86.0% | 79.9% | 2/7 | 5/43 |
| greedy | desk | 94% | 88.0% | 94.0% | 78.0% | 1/3 | 5/47 |
| greedy | bookcase | 92% | 96.0% | 92.0% | 86.4% | 1/4 | 1/46 |
| vote5 | sofa_3seat | 42% | 62.0% | 58.0% | 62.0% | 11/29 | 8/21 |
| vote5 | double_bed | 14% | 78.0% | 86.0% | 69.3% | 8/43 | 3/7 |
| vote5 | wardrobe | 86% | 86.0% | 86.0% | 79.9% | 2/7 | 5/43 |
| vote5 | desk | 94% | 86.0% | 94.0% | 77.0% | 1/3 | 6/47 |
| vote5 | bookcase | 92% | 94.0% | 92.0% | 73.9% | 2/4 | 1/46 |
