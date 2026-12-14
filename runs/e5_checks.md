# E5 checks (2026-12-14)

## (1) Same 270 SeaDronesSee images: stale-map loss at input vs native scale

AP_small points; 95% paired bootstrap over the 8 video groups (2,000 draws, same draws in both pipelines).

| density | input: clean - none | input: clean - stale | native: clean - none | native: clean - stale | input - native (stale loss) |
| --- | --- | --- | --- | --- | --- |
| 0.03% | +3.17 [-0.49, +6.19] | +1.69 [-0.55, +3.59] | +0.10 [-1.39, +1.10] | +0.24 [-0.61, +1.21] | +1.45 [-0.30, +2.43] |
| 0.25% | +6.11 [+1.55, +8.68] | +3.56 [-0.95, +6.85] | +2.26 [+0.52, +3.79] | +0.62 [-1.57, +1.81] | +2.95 [+0.37, +5.14] |

## (2) SeaDronesSee leave-one-video-out (1,780 images)

Row 0 = all 8 videos; other rows drop one video group.

| dropped | weak - strong 0.25% | weak - strong 1% | clean - stale 0.03% | clean - stale 0.25% |
| --- | --- | --- | --- | --- |
| (none) | +3.25 | +6.77 | +1.93 | +3.78 |
| video|m210|NorthSea_Sat_Z30_DJI005|NorthSea_Sat_Z30_DJI005.MP4 | +2.85 | +4.79 | +2.78 | +5.04 |
| video|mavic|DJI_0055|DJI_0055.MP4 | +3.44 | +7.14 | +2.16 | +4.11 |
| video|mavic|DJI_0057|DJI_0057.MP4 | +3.25 | +6.77 | +1.93 | +3.78 |
| video|mavic|DJI_0065|DJI_0065.MP4 | +3.24 | +6.77 | +1.92 | +3.76 |
| video|mavic|DJI_0069|DJI_0069.MP4 | +3.24 | +6.77 | +1.90 | +3.76 |
| video|mavic|NorthSea_Fri_DJI_0110|NorthSea_Fri_DJI_0110.MP4 | +3.98 | +11.34 | +0.31 | +1.14 |
| video|mavic|NorthSea_Fri_DJI_0117|NorthSea_Fri_DJI_0117.MP4 | +3.15 | +6.57 | +2.04 | +3.84 |
| video|mavic|NorthSea_Sat_DJI_0131|NorthSea_Sat_DJI_0131.MP4 | +3.18 | +6.85 | +1.85 | +3.70 |
| min over drops | +2.85 | +4.79 | +0.31 | +1.14 |