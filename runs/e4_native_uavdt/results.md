# E4 native-resolution injection, uavdt: 1309 images, defects at native size, R0 seed 42

AP_small points, mean of 3 sensors, 95% paired bootstrap over videos (2,000 draws).

| density | missing weak / mid / sat | refresh found weak / mid / sat | false flags |
| --- | --- | --- | --- |
| 0.03% | 1104 / 1100 / 1096 | 18 / 1046 / 1087 | 1889 |
| 0.25% | 9125 / 9198 / 9277 | 110 / 8771 / 9206 | 1931 |

Clean AP_small 9.14

| density | none | all | miss_strong | miss_rand | miss_weak | refreshed | clean - none | weak - strong | weak - rand | refreshed - stale | all - refreshed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.03% | 9.27 | 9.14 | 9.26 | 9.16 | 9.17 | 9.14 | -0.12 [-0.34, +0.05] | -0.10 [-0.31, +0.04] | +0.01 [-0.07, +0.13] | -0.02 [-0.08, +0.10] | +0.00 [-0.01, +0.01] |
| 0.25% | 8.77 | 9.18 | 9.04 | 9.17 | 9.16 | 9.18 | +0.37 [-0.01, +0.88] | +0.12 [-0.42, +0.56] | -0.01 [-0.35, +0.34] | +0.01 [-0.31, +0.34] | +0.00 [-0.06, +0.02] |