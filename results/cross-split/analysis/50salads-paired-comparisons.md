# Paired official comparisons for 50salads

Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. Seed SD is the sample standard deviation of the paired difference across those seeds.

| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |
|---|---|---|---|---:|---:|---:|---|---|---:|
| B1 vs B0 | mstcn / mstcn | 2,3,4,5 | 0,1,2,3,4 | 18.28 | 16.25 | +2.03 | +0.54 to +4.01 | subject | 1.58 |
| B2 vs B0 | mstcn / mstcn | 2,3,4,5 | 0,1,2,3,4 | 16.84 | 16.25 | +0.59 | +0.06 to +1.19 | subject | 0.32 |
| in_sample vs B0 | mstcn / mstcn | 2,3,4,5 | 0,1,2,3,4 | 16.87 | 16.25 | +0.62 | -0.63 to +1.63 | subject | 0.83 |
| proposed vs B0 | gt / gt | 2,3,4,5 | 0,1,2,3,4 | 24.11 | 22.15 | +1.95 | -0.43 to +3.77 | subject | 1.51 |
| proposed vs B0 | mstcn / mstcn | 2,3,4,5 | 0,1,2,3,4 | 18.31 | 16.25 | +2.05 | +0.27 to +3.75 | subject | 0.51 |
| proposed vs B1 | mstcn / mstcn | 2,3,4,5 | 0,1,2,3,4 | 18.31 | 18.28 | +0.03 | -2.29 to +2.00 | subject | 1.84 |
| proposed vs in_sample | mstcn / mstcn | 2,3,4,5 | 0,1,2,3,4 | 18.31 | 16.87 | +1.43 | -0.68 to +3.77 | subject | 0.86 |
