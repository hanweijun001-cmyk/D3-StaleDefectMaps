# E4 native-resolution injection, sds: 270 images, defects at native size, R0 seed 42

AP_small points, mean of 3 sensors, 95% paired bootstrap over videos (2,000 draws).

| density | missing weak / mid / sat | refresh found weak / mid / sat | false flags |
| --- | --- | --- | --- |
| 0.03% | 6075 / 6010 / 5945 | 79 / 5861 / 5939 | 0 |
| 0.25% | 50403 / 50006 / 49927 | 626 / 48684 / 49844 | 0 |

Clean AP_small 10.42

| density | none | all | miss_strong | miss_rand | miss_weak | refreshed | clean - none | weak - strong | weak - rand | refreshed - stale | all - refreshed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.03% | 10.32 | 10.45 | 9.99 | 10.17 | 10.44 | 10.43 | +0.10 [-1.39, +1.10] | +0.44 [-0.73, +1.57] | +0.26 [-0.60, +1.21] | +0.26 [-0.59, +1.20] | +0.02 [-0.02, +0.07] |
| 0.25% | 8.15 | 10.45 | 8.55 | 9.80 | 10.45 | 10.48 | +2.26 [+0.52, +3.79] | +1.90 [-0.29, +3.62] | +0.65 [-1.55, +1.95] | +0.68 [-1.50, +1.89] | -0.03 [-0.12, -0.00] |