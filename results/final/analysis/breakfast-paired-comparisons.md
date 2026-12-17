# Paired official comparisons for breakfast

Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. Seed SD is the sample standard deviation of the paired difference across those seeds.

| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |
|---|---|---|---|---:|---:|---:|---|---|---:|
| B1 vs B0 | mstcn / mstcn | 1,2,3,4 | 0,1,2,3,4 | 7.71 | 6.47 | +1.24 | +1.10 to +1.63 | subject | 0.32 |
| B2 vs B0 | mstcn / mstcn | 1,2,3,4 | 0,1,2,3,4 | 8.40 | 6.47 | +1.94 | +1.51 to +2.47 | subject | 0.12 |
| in_sample vs B0 | mstcn / mstcn | 1,2,3,4 | 0,1,2,3,4 | 10.06 | 6.47 | +3.60 | +3.34 to +4.24 | subject | 0.35 |
| proposed vs B0 | gt / gt | 1,2,3,4 | 0,1,2,3,4 | 47.99 | 47.36 | +0.63 | -0.80 to +1.42 | subject | 1.39 |
| proposed vs B0 | mstcn / mstcn | 1,2,3,4 | 0,1,2,3,4 | 9.23 | 6.47 | +2.77 | +2.57 to +3.36 | subject | 0.36 |
| proposed vs B1 | mstcn / mstcn | 1,2,3,4 | 0,1,2,3,4 | 9.23 | 7.71 | +1.52 | +1.22 to +2.03 | subject | 0.37 |
| proposed vs in_sample | mstcn / mstcn | 1,2,3,4 | 0,1,2,3,4 | 9.23 | 10.06 | -0.83 | -1.18 to -0.44 | subject | 0.20 |
