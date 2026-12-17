# Official test results

Primary metric: mean MoC over eight settings, then equal-weight splits; seed SD is sample SD.
A single seed has no SD estimate. Incomplete split coverage is shown explicitly.

| Dataset | Method | Observations | Splits | Seeds | Mean MoC | Seed SD |
|---|---|---|---|---:|---:|---:|
| 50salads | B0 | gt | 1 | 5 | 18.90 | 3.08 |
| 50salads | B0 | mstcn | 1 | 5 | 15.27 | 2.78 |
| 50salads | B1 | gt | 1 | 5 | 19.22 | 1.20 |
| 50salads | B1 | mstcn | 1 | 5 | 15.51 | 0.92 |
| 50salads | B2 | gt | 1 | 5 | 18.90 | 3.08 |
| 50salads | B2 | mstcn | 1 | 5 | 13.87 | 2.78 |
| 50salads | in_sample | gt | 1 | 5 | 18.46 | 2.50 |
| 50salads | in_sample | mstcn | 1 | 5 | 15.47 | 1.81 |
| 50salads | proposed | gt | 1 | 5 | 20.21 | 2.55 |
| 50salads | proposed | mstcn | 1 | 5 | 15.95 | 2.68 |
| breakfast | B0 | gt | 1 | 5 | 46.67 | 2.18 |
| breakfast | B0 | mstcn | 1 | 5 | 4.83 | 0.32 |
| breakfast | B1 | gt | 1 | 5 | 49.43 | 2.03 |
| breakfast | B1 | mstcn | 1 | 5 | 5.68 | 0.56 |
| breakfast | B2 | gt | 1 | 5 | 46.64 | 2.13 |
| breakfast | B2 | mstcn | 1 | 5 | 5.52 | 0.36 |
| breakfast | in_sample | gt | 1 | 5 | 48.07 | 1.59 |
| breakfast | in_sample | mstcn | 1 | 5 | 8.02 | 0.40 |
| breakfast | proposed | gt | 1 | 5 | 48.55 | 3.14 |
| breakfast | proposed | mstcn | 1 | 5 | 7.38 | 0.47 |
