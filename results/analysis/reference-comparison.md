# Action anticipation by prediction horizon

Scores are mean-over-classes accuracy (%). Each column predicts a fraction of the full video. Local scores weight each listed split and seed equally.

## 50salads

| Origin | Method | Observed input | Splits | Seeds | Observed | Predict 10% | 20% | 30% | 50% |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Local | B0 | GT labels | 1 | 0 | 20% | 45.73 | 25.56 | 22.44 | 17.61 |
| Local | B0 | GT labels | 1 | 0 | 30% | 19.64 | 10.99 | 8.80 | 11.36 |
| Local | B0 | MS-TCN labels | 1 | 0 | 20% | 32.92 | 19.03 | 17.26 | 15.29 |
| Local | B0 | MS-TCN labels | 1 | 0 | 30% | 11.04 | 10.90 | 12.18 | 13.53 |
| Published | RNN (2018) | GT labels | 1,2,3,4,5 | — | 20% | 42.30 | 31.19 | 25.22 | 16.82 |
| Published | RNN (2018) | GT labels | 1,2,3,4,5 | — | 30% | 44.19 | 29.51 | 19.96 | 10.38 |
| Published | FUTR (2022) | I3D features | 1,2,3,4,5 | — | 20% | 39.55 | 27.54 | 23.31 | 17.77 |
| Published | FUTR (2022) | I3D features | 1,2,3,4,5 | — | 30% | 35.15 | 24.86 | 24.22 | 15.26 |

## breakfast

| Origin | Method | Observed input | Splits | Seeds | Observed | Predict 10% | 20% | 30% | 50% |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Local | B0 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 20% | 57.23 | 47.31 | 42.52 | 38.00 |
| Local | B0 | GT labels | 1,2,3,4 | 0,1,2,3,4 | 30% | 60.65 | 49.88 | 43.78 | 40.67 |
| Published | RNN (2018) | GT labels | 1,2,3,4 | — | 20% | 60.35 | 50.44 | 45.28 | 40.42 |
| Published | RNN (2018) | GT labels | 1,2,3,4 | — | 30% | 61.45 | 50.25 | 44.90 | 41.75 |
| Published | FUTR (2022) | I3D features | 1,2,3,4 | — | 20% | 27.70 | 24.55 | 22.83 | 22.04 |
| Published | FUTR (2022) | I3D features | 1,2,3,4 | — | 30% | 32.27 | 29.88 | 27.49 | 25.87 |

The RNN reference uses ground-truth actions. Both papers describe 17 fine-grained actions on 50Salads. This project scores the release’s 19 labels, including action start and end. [Abu Farha et al., Table 1](https://openaccess.thecvf.com/content_cvpr_2018/papers/Abu_Farha_When_Will_You_CVPR_2018_paper.pdf)

FUTR anticipates from visual features. Its published rows use the CVPR paper’s Table 1. The authors’ checkpoint README lists different scores and labels its longest prediction column 40%. [Gong et al., Table 1](https://openaccess.thecvf.com/content/CVPR2022/papers/Gong_Future_Transformer_for_Long-Term_Action_Anticipation_CVPR_2022_paper.pdf) · [Checkpoint README](https://github.com/gongda0e/FUTR)
