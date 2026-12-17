# Paired official comparisons for 50salads

Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. Seed SD is the sample standard deviation of the paired difference across those seeds.

| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |
|---|---|---|---|---:|---:|---:|---|---|---:|
| B1 vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 15.51 | 15.27 | +0.24 | -0.60 to +1.31 | subject | 2.77 |
| B2 vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 13.87 | 15.27 | -1.41 | -4.52 to +0.02 | subject | 0.11 |
| in_sample vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 15.47 | 15.27 | +0.20 | -1.34 to +2.05 | subject | 2.59 |
| proposed vs B0 | gt / gt | 1 | 0,1,2,3,4 | 20.21 | 18.90 | +1.31 | -3.38 to +5.38 | subject | 3.35 |
| proposed vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 15.95 | 15.27 | +0.67 | -4.56 to +4.93 | subject | 2.75 |
| proposed vs B1 | mstcn / mstcn | 1 | 0,1,2,3,4 | 15.95 | 15.51 | +0.44 | -5.61 to +5.50 | subject | 2.35 |
| proposed vs in_sample | mstcn / mstcn | 1 | 0,1,2,3,4 | 15.95 | 15.47 | +0.48 | -3.81 to +3.73 | subject | 2.52 |
