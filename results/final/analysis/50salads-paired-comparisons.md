# Paired official comparisons for 50salads

Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. Seed SD is the sample standard deviation of the paired difference across those seeds.

| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |
|---|---|---|---|---:|---:|---:|---|---|---:|
| B1 vs B0 | mstcn / mstcn | 1,2,3,4,5 | 0,1,2,3,4 | 17.73 | 16.06 | +1.67 | +0.45 to +3.22 | subject | 1.17 |
| B2 vs B0 | mstcn / mstcn | 1,2,3,4,5 | 0,1,2,3,4 | 16.25 | 16.06 | +0.19 | -0.49 to +0.82 | subject | 0.26 |
| in_sample vs B0 | mstcn / mstcn | 1,2,3,4,5 | 0,1,2,3,4 | 16.59 | 16.06 | +0.53 | -0.54 to +1.44 | subject | 0.90 |
| proposed vs B0 | gt / gt | 1,2,3,4,5 | 0,1,2,3,4 | 23.33 | 21.50 | +1.82 | -0.16 to +3.53 | subject | 1.32 |
| proposed vs B0 | mstcn / mstcn | 1,2,3,4,5 | 0,1,2,3,4 | 17.84 | 16.06 | +1.78 | +0.02 to +3.36 | subject | 0.67 |
| proposed vs B1 | mstcn / mstcn | 1,2,3,4,5 | 0,1,2,3,4 | 17.84 | 17.73 | +0.11 | -2.12 to +2.04 | subject | 1.82 |
| proposed vs in_sample | mstcn / mstcn | 1,2,3,4,5 | 0,1,2,3,4 | 17.84 | 16.59 | +1.24 | -0.64 to +3.29 | subject | 1.07 |
