# Official test results

Primary metric: mean MoC over eight settings, then equal-weight splits; seed SD is sample SD.
A single seed has no SD estimate. Incomplete split coverage is shown explicitly.

| Dataset | Method | Observations | Splits | Seeds | Mean MoC | Seed SD |
|---|---|---|---|---:|---:|---:|
| 50salads | B0 | gt | 1 | 1 | 20.27 | — |
| 50salads | B0 | mstcn | 1 | 1 | 16.52 | — |
| breakfast | B0 | gt | 1,2,3,4 | 5 | 47.50 | 0.78 |
