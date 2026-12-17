# Official test results

Primary metric: mean MoC over eight settings, then equal-weight splits; seed SD is sample SD.
A single seed has no SD estimate. Incomplete split coverage is shown explicitly.

| Dataset | Method | Observations | Splits | Seeds | Mean MoC | Seed SD |
|---|---|---|---|---:|---:|---:|
| 50salads | B0 | gt | 1,2,3,4,5 | 5 | 21.50 | 1.53 |
| 50salads | B0 | mstcn | 1,2,3,4,5 | 5 | 16.06 | 0.80 |
| 50salads | B1 | gt | 1,2,3,4,5 | 5 | 23.86 | 1.41 |
| 50salads | B1 | mstcn | 1,2,3,4,5 | 5 | 17.73 | 1.03 |
| 50salads | B2 | gt | 1,2,3,4,5 | 5 | 21.50 | 1.53 |
| 50salads | B2 | mstcn | 1,2,3,4,5 | 5 | 16.25 | 1.05 |
| 50salads | in_sample | gt | 1,2,3,4,5 | 5 | 21.36 | 1.26 |
| 50salads | in_sample | mstcn | 1,2,3,4,5 | 5 | 16.59 | 1.15 |
| 50salads | proposed | gt | 1,2,3,4,5 | 5 | 23.33 | 1.22 |
| 50salads | proposed | mstcn | 1,2,3,4,5 | 5 | 17.84 | 1.21 |
| breakfast | B0 | gt | 1,2,3,4 | 5 | 47.36 | 0.76 |
| breakfast | B0 | mstcn | 1,2,3,4 | 5 | 6.47 | 0.26 |
| breakfast | B1 | gt | 1,2,3,4 | 5 | 50.59 | 1.11 |
| breakfast | B1 | mstcn | 1,2,3,4 | 5 | 7.71 | 0.17 |
| breakfast | B2 | gt | 1,2,3,4 | 5 | 47.35 | 0.75 |
| breakfast | B2 | mstcn | 1,2,3,4 | 5 | 8.40 | 0.19 |
| breakfast | in_sample | gt | 1,2,3,4 | 5 | 47.53 | 0.61 |
| breakfast | in_sample | mstcn | 1,2,3,4 | 5 | 10.06 | 0.18 |
| breakfast | proposed | gt | 1,2,3,4 | 5 | 47.99 | 0.82 |
| breakfast | proposed | mstcn | 1,2,3,4 | 5 | 9.23 | 0.33 |
