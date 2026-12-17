# Paired official comparisons for 50salads

Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. Seed SD is the sample standard deviation of the paired difference across those seeds.

| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |
|---|---|---|---|---:|---:|---:|---|---|---:|
| B1 vs B0 | mstcn / mstcn | 1 | 0 | 15.20 | 12.42 | +2.78 | +0.35 to +5.32 | subject | — |
| B2 vs B0 | mstcn / mstcn | 1 | 0 | 11.00 | 12.42 | -1.42 | -3.74 to +0.00 | subject | — |
| in_sample vs B0 | mstcn / mstcn | 1 | 0 | 13.88 | 12.42 | +1.46 | +0.42 to +2.91 | subject | — |
| proposed vs B0 | gt / gt | 1 | 0 | 21.53 | 15.71 | +5.81 | +1.21 to +9.44 | subject | — |
| proposed vs B0 | mstcn / mstcn | 1 | 0 | 16.97 | 12.42 | +4.55 | -0.88 to +8.91 | subject | — |
| proposed vs B1 | mstcn / mstcn | 1 | 0 | 16.97 | 15.20 | +1.77 | -5.94 to +7.80 | subject | — |
| proposed vs in_sample | mstcn / mstcn | 1 | 0 | 16.97 | 13.88 | +3.09 | -2.32 to +7.74 | subject | — |
