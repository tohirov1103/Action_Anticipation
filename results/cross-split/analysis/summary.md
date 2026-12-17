# Official test results

Primary metric: mean MoC over eight settings, then equal-weight splits; seed SD is sample SD.
A single seed has no SD estimate. Incomplete split coverage is shown explicitly.

| Dataset | Method | Observations | Splits | Seeds | Mean MoC | Seed SD |
|---|---|---|---|---:|---:|---:|
| 50salads | B0 | gt | 2,3,4,5 | 5 | 22.15 | 1.47 |
| 50salads | B0 | mstcn | 2,3,4,5 | 5 | 16.25 | 0.57 |
| 50salads | B1 | gt | 2,3,4,5 | 5 | 25.02 | 1.50 |
| 50salads | B1 | mstcn | 2,3,4,5 | 5 | 18.28 | 1.28 |
| 50salads | B2 | gt | 2,3,4,5 | 5 | 22.15 | 1.47 |
| 50salads | B2 | mstcn | 2,3,4,5 | 5 | 16.84 | 0.79 |
| 50salads | in_sample | gt | 2,3,4,5 | 5 | 22.08 | 1.11 |
| 50salads | in_sample | mstcn | 2,3,4,5 | 5 | 16.87 | 1.11 |
| 50salads | proposed | gt | 2,3,4,5 | 5 | 24.11 | 1.37 |
| 50salads | proposed | mstcn | 2,3,4,5 | 5 | 18.31 | 1.06 |
| breakfast | B0 | gt | 2,3,4 | 5 | 47.59 | 0.89 |
| breakfast | B0 | mstcn | 2,3,4 | 5 | 7.01 | 0.36 |
| breakfast | B1 | gt | 2,3,4 | 5 | 50.97 | 1.44 |
| breakfast | B1 | mstcn | 2,3,4 | 5 | 8.39 | 0.24 |
| breakfast | B2 | gt | 2,3,4 | 5 | 47.59 | 0.89 |
| breakfast | B2 | mstcn | 2,3,4 | 5 | 9.37 | 0.32 |
| breakfast | in_sample | gt | 2,3,4 | 5 | 47.35 | 0.47 |
| breakfast | in_sample | mstcn | 2,3,4 | 5 | 10.74 | 0.11 |
| breakfast | proposed | gt | 2,3,4 | 5 | 47.80 | 1.14 |
| breakfast | proposed | mstcn | 2,3,4 | 5 | 9.85 | 0.49 |
