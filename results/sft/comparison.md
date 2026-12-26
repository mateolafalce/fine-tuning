## no_cot

| Prompt | Input | CoT | Answer | Total output | Output change | Accuracy (95% CI) | Accuracy vs original | Truncated | Articles per 100 words |
|---|---|---|---|---|---|---|---|---|---|
| original | 82 | 0 | 273 | 273 | - | 82.0% [79.8, 83.9] | - | 1 | 6.3 |
| brief | 90 | 0 | 138 | 138 | -50% | 74.4% [72.0, 76.7] | -7.6 pts [-9.9, -5.3] | 1 | 5.2 |
| caveman | 564 | 0 | 103 | 103 | -62% | 61.2% [58.5, 63.8] | -20.8 pts [-23.6, -18.1] | 14 | 2.1 |
| trained: lora-lr0.0002-n1319 | 82 | 0 | 105 | 105 | -62% | 62.1% [59.4, 64.7] | -19.9 pts [-22.5, -17.2] | 20 | 1.4 |
| trained: full-lr1e-05-n1319 | 82 | 0 | 134 | 134 | -51% | 66.1% [63.5, 68.6] | -15.8 pts [-18.5, -13.4] | 27 | 5.1 |

Mean tokens per question, n = 1319.

## cot

| Prompt | Input | CoT | Answer | Total output | Output change | Accuracy (95% CI) | Accuracy vs original | Truncated | Articles per 100 words |
|---|---|---|---|---|---|---|---|---|---|
| original | 78 | 2114 | 284 | 2399 | - | 88.6% [86.8, 90.2] | - | 41 | 8.3 |
| brief | 86 | 997 | 195 | 1192 | -50% | 89.5% [87.7, 91.0] | +0.8 pts [-0.6, +2.3] | 11 | 7.4 |
| caveman | 560 | 601 | 61 | 662 | -72% | 88.1% [86.2, 89.7] | -0.5 pts [-2.2, +1.1] | 2 | 0.5 |
| trained: lora-lr0.0002-n1319 | 78 | 592 | 57 | 650 | -73% | 87.9% [86.1, 89.6] | -0.7 pts [-2.4, +0.9] | 2 | 0.5 |
| trained: full-lr1e-05-n1319 | 78 | 622 | 59 | 681 | -72% | 87.7% [85.8, 89.4] | -0.9 pts [-2.5, +0.8] | 7 | 0.6 |

Mean tokens per question, n = 1319.
