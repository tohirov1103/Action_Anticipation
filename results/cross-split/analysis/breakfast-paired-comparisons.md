# Paired official comparisons for breakfast

Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. Seed SD is the sample standard deviation of the paired difference across those seeds.

| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |
|---|---|---|---|---:|---:|---:|---|---|---:|
| B1 vs B0 | mstcn / mstcn | 2,3,4 | 0,1,2,3,4 | 8.39 | 7.01 | +1.37 | +1.19 to +1.83 | subject | 0.32 |
| B2 vs B0 | mstcn / mstcn | 2,3,4 | 0,1,2,3,4 | 9.37 | 7.01 | +2.35 | +1.89 to +2.99 | subject | 0.15 |
| in_sample vs B0 | mstcn / mstcn | 2,3,4 | 0,1,2,3,4 | 10.74 | 7.01 | +3.73 | +3.40 to +4.37 | subject | 0.43 |
| proposed vs B0 | gt / gt | 2,3,4 | 0,1,2,3,4 | 47.80 | 47.59 | +0.21 | -1.66 to +1.02 | subject | 1.75 |
| proposed vs B0 | mstcn / mstcn | 2,3,4 | 0,1,2,3,4 | 9.85 | 7.01 | +2.84 | +2.59 to +3.49 | subject | 0.47 |
| proposed vs B1 | mstcn / mstcn | 2,3,4 | 0,1,2,3,4 | 9.85 | 8.39 | +1.46 | +1.08 to +2.00 | subject | 0.56 |
| proposed vs in_sample | mstcn / mstcn | 2,3,4 | 0,1,2,3,4 | 9.85 | 10.74 | -0.89 | -1.24 to -0.41 | subject | 0.45 |
