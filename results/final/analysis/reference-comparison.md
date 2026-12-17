# Action anticipation by prediction horizon

Scores are mean-over-classes accuracy (%). Each column predicts a fraction of the full video. Local scores weight each listed split and seed equally.

## 50salads

| Origin | Method | Observed input | Splits | Seeds | Observed | Predict 10% | 20% | 30% | 50% |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Local | B0 | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 32.18 | 23.77 | 21.03 | 15.05 |
| Local | B0 | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 30.82 | 19.73 | 17.04 | 12.41 |
| Local | B0 | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 20.58 | 16.22 | 14.46 | 12.09 |
| Local | B0 | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 22.85 | 17.02 | 14.08 | 11.17 |
| Local | B1 | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 34.17 | 26.54 | 21.59 | 16.45 |
| Local | B1 | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 36.73 | 22.78 | 18.97 | 13.66 |
| Local | B1 | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 22.88 | 19.50 | 15.93 | 13.43 |
| Local | B1 | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 26.23 | 17.43 | 15.09 | 11.31 |
| Local | B2 | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 32.18 | 23.77 | 21.03 | 15.05 |
| Local | B2 | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 30.82 | 19.73 | 17.04 | 12.41 |
| Local | B2 | Smoothed MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 20.88 | 16.44 | 14.36 | 11.72 |
| Local | B2 | Smoothed MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 22.90 | 17.28 | 14.61 | 11.75 |
| Local | in_sample | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 32.22 | 24.73 | 21.52 | 15.32 |
| Local | in_sample | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 29.75 | 17.82 | 15.48 | 14.01 |
| Local | in_sample | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 22.65 | 18.09 | 15.92 | 12.85 |
| Local | in_sample | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 20.68 | 15.84 | 14.93 | 11.79 |
| Local | proposed | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 34.95 | 26.45 | 22.22 | 16.66 |
| Local | proposed | GT labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 32.15 | 21.62 | 17.88 | 14.67 |
| Local | proposed | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 20% | 25.07 | 20.31 | 16.60 | 13.52 |
| Local | proposed | MS-TCN labels | 1,2,3,4,5 | 0,1,2,3,4 | 30% | 23.79 | 17.21 | 14.09 | 12.10 |
| Published | RNN (2018) | GT labels | 1,2,3,4,5 | — | 20% | 42.30 | 31.19 | 25.22 | 16.82 |
| Published | RNN (2018) | GT labels | 1,2,3,4,5 | — | 30% | 44.19 | 29.51 | 19.96 | 10.38 |
| Published | FUTR (2022) | I3D features | 1,2,3,4,5 | — | 20% | 39.55 | 27.54 | 23.31 | 17.77 |
| Published | FUTR (2022) | I3D features | 1,2,3,4,5 | — | 30% | 35.15 | 24.86 | 24.22 | 15.26 |

## breakfast

| Origin | Method | Observed input | Splits | Seeds | Observed | Predict 10% | 20% | 30% | 50% |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Local | B0 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 57.59 | 47.52 | 42.59 | 38.23 |
| Local | B0 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 60.33 | 49.28 | 43.35 | 39.98 |
| Local | B0 | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 5.67 | 5.38 | 5.32 | 5.17 |
| Local | B0 | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 7.51 | 7.72 | 7.60 | 7.37 |
| Local | B1 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 61.09 | 50.29 | 45.76 | 41.11 |
| Local | B1 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 64.26 | 52.69 | 46.90 | 42.60 |
| Local | B1 | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 6.06 | 6.39 | 6.75 | 6.35 |
| Local | B1 | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 8.33 | 9.52 | 8.73 | 9.56 |
| Local | B2 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 57.48 | 47.39 | 42.47 | 38.06 |
| Local | B2 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 60.41 | 49.36 | 43.50 | 40.14 |
| Local | B2 | Smoothed MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 7.15 | 6.67 | 6.46 | 6.25 |
| Local | B2 | Smoothed MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 11.22 | 10.50 | 9.62 | 9.37 |
| Local | in_sample | GT labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 58.42 | 46.45 | 41.65 | 36.55 |
| Local | in_sample | GT labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 63.56 | 51.01 | 43.58 | 39.03 |
| Local | in_sample | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 7.73 | 9.38 | 10.09 | 9.72 |
| Local | in_sample | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 9.41 | 11.13 | 11.60 | 11.44 |
| Local | proposed | GT labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 60.00 | 47.92 | 42.04 | 36.66 |
| Local | proposed | GT labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 63.96 | 51.24 | 43.27 | 38.82 |
| Local | proposed | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 7.39 | 8.21 | 8.70 | 8.47 |
| Local | proposed | MS-TCN labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 9.30 | 10.91 | 10.57 | 10.32 |
| Published | RNN (2018) | GT labels | 1,2,3,4 | — | 20% | 60.35 | 50.44 | 45.28 | 40.42 |
| Published | RNN (2018) | GT labels | 1,2,3,4 | — | 30% | 61.45 | 50.25 | 44.90 | 41.75 |
| Published | FUTR (2022) | I3D features | 1,2,3,4 | — | 20% | 27.70 | 24.55 | 22.83 | 22.04 |
| Published | FUTR (2022) | I3D features | 1,2,3,4 | — | 30% | 32.27 | 29.88 | 27.49 | 25.87 |

The RNN reference uses ground-truth actions. Both papers describe 17 fine-grained actions on 50Salads. This project scores the release’s 19 labels, including action start and end. [Abu Farha et al., Table 1](https://openaccess.thecvf.com/content_cvpr_2018/papers/Abu_Farha_When_Will_You_CVPR_2018_paper.pdf)

FUTR anticipates from visual features. Its published rows use the CVPR paper’s Table 1. The authors’ checkpoint README lists different scores and labels its longest prediction column 40%. [Gong et al., Table 1](https://openaccess.thecvf.com/content/CVPR2022/papers/Gong_Future_Transformer_for_Long-Term_Action_Anticipation_CVPR_2022_paper.pdf) · [Checkpoint README](https://github.com/gongda0e/FUTR)
