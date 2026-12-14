# Map refresh on SeaDronesSee: 1,620 test images after the 20-image refresh window of each of 8 videos, R0 seed 42

Stale map misses a random third of the true defects. Refresh rule and tau = 0.09 unchanged from UAVDT (E0).
Points; mean over 3 sensor seeds; 95% paired bootstrap over video groups (2,000 draws).

## Refresh found (summed over 8 videos and 3 seeds)

| density | missing weak / mid / saturated | found weak / mid / saturated | false flags |
| --- | --- | --- | --- |
| 0.03% | 184 / 182 / 186 | 6 / 177 / 186 | 0 |
| 0.25% | 1541 / 1534 / 1533 | 17 / 1499 / 1531 | 0 |
| 1% | 6098 / 6130 / 6204 | 62 / 5939 / 6201 | 0 |

## AP_small

Clean 10.65

| density | none | stale | refreshed | all | refreshed - stale | all - refreshed |
| --- | --- | --- | --- | --- | --- | --- |
| 0.03% | 7.45 | 8.81 | 10.56 | 10.65 | +1.75 [+0.07, +3.37] | +0.10 [-0.17, +0.24] |
| 0.25% | 4.61 | 6.87 | 9.72 | 10.63 | +2.85 [+0.53, +4.71] | +0.91 [-0.22, +2.23] |
| 1% | 2.63 | 4.02 | 8.96 | 10.52 | +4.94 [+2.65, +8.03] | +1.56 [-0.20, +3.48] |

## AP

Clean 33.52

| density | none | stale | refreshed | all | refreshed - stale | all - refreshed |
| --- | --- | --- | --- | --- | --- | --- |
| 0.03% | 32.57 | 33.26 | 33.52 | 33.53 | +0.26 [-0.35, +1.05] | +0.00 [-0.02, +0.04] |
| 0.25% | 26.85 | 30.93 | 33.42 | 33.53 | +2.49 [+0.10, +4.43] | +0.11 [-0.07, +0.40] |
| 1% | 20.71 | 25.50 | 33.32 | 33.48 | +7.82 [+4.14, +9.61] | +0.16 [-0.30, +1.03] |