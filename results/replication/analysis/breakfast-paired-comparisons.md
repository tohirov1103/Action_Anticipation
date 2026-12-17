# Paired official comparisons for breakfast

Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. Seed SD is the sample standard deviation of the paired difference across those seeds.

| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |
|---|---|---|---|---:|---:|---:|---|---|---:|
| B1 vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 5.68 | 4.83 | +0.85 | +0.49 to +1.39 | subject | 0.65 |
| B2 vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 5.52 | 4.83 | +0.69 | -0.38 to +1.60 | subject | 0.12 |
| in_sample vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 8.02 | 4.83 | +3.19 | +2.54 to +4.52 | subject | 0.48 |
| proposed vs B0 | gt / gt | 1 | 0,1,2,3,4 | 48.55 | 46.67 | +1.88 | +0.43 to +3.91 | subject | 3.15 |
| proposed vs B0 | mstcn / mstcn | 1 | 0,1,2,3,4 | 7.38 | 4.83 | +2.55 | +1.98 to +3.62 | subject | 0.45 |
| proposed vs B1 | mstcn / mstcn | 1 | 0,1,2,3,4 | 7.38 | 5.68 | +1.70 | +1.13 to +2.63 | subject | 0.55 |
| proposed vs in_sample | mstcn / mstcn | 1 | 0,1,2,3,4 | 7.38 | 8.02 | -0.64 | -1.61 to +0.09 | subject | 0.60 |
