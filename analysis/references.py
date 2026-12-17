"""Published Table 1 reference scores and the local official-test scores at the same horizons."""

import csv
import io

import numpy as np

from anticipation.artifacts import atomic_text
from anticipation.protocol import ALPHAS, BETAS
from segmentation.verify import EXPECTED


RNN_PAPER = "https://openaccess.thecvf.com/content_cvpr_2018/papers/Abu_Farha_When_Will_You_CVPR_2018_paper.pdf"
FUTR_PAPER = "https://openaccess.thecvf.com/content/CVPR2022/papers/Gong_Future_Transformer_for_Long-Term_Action_Anticipation_CVPR_2022_paper.pdf"
FUTR_REPO = "https://github.com/gongda0e/FUTR"

# MoC in percent. Each row fixes alpha and lists beta = .1, .2, .3, .5.
# Abu Farha et al. report fractions; Gong et al. report percentages.
PUBLISHED = {
    "breakfast": [
        ("RNN (2018)", "GT labels", RNN_PAPER, ((60.35, 50.44, 45.28, 40.42), (61.45, 50.25, 44.90, 41.75))),
        ("FUTR (2022)", "I3D features", FUTR_PAPER, ((27.70, 24.55, 22.83, 22.04), (32.27, 29.88, 27.49, 25.87))),
    ],
    "50salads": [
        ("RNN (2018)", "GT labels", RNN_PAPER, ((42.30, 31.19, 25.22, 16.82), (44.19, 29.51, 19.96, 10.38))),
        ("FUTR (2022)", "I3D features", FUTR_PAPER, ((39.55, 27.54, 23.31, 17.77), (35.15, 24.86, 24.22, 15.26))),
    ],
}


def write_reference_table(groups, out):
    """Produce a descriptive table. Published aggregate values have no run or seed identity."""
    rows = []
    local = {}
    for (dataset, method, source, seed), splits in groups.items():
        local.setdefault((dataset, method, source), {})[seed] = splits
    for (dataset, method, source), seeds in sorted(local.items()):
        splits = sorted(next(iter(seeds.values())), key=int)
        if any(set(values) != set(splits) for values in seeds.values()):
            raise ValueError(f"unequal split coverage between seeds: {dataset}/{method}/{source}")
        inputs = {"gt": "GT labels", "mstcn": "MS-TCN labels"}.get(source, source)
        if method == "B2" and source == "mstcn":
            inputs = "Smoothed MS-TCN labels"
        for alpha in ALPHAS:
            scores = [np.mean([np.mean([values[s][alpha, beta] for s in splits]) for values in seeds.values()])
                      for beta in BETAS]
            rows.append((dataset, "Local", method, inputs, ",".join(splits), ",".join(sorted(seeds, key=int)),
                         alpha, *scores, ""))
    datasets = sorted({key[0] for key in groups})
    for dataset in datasets:
        for method, inputs, url, grid in PUBLISHED.get(dataset, []):
            splits = ",".join(str(s) for s in range(1, EXPECTED[dataset][2] + 1))
            for alpha, scores in zip(ALPHAS, grid):
                rows.append((dataset, "Published", method, inputs, splits, "", alpha, *scores, url))

    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["dataset", "origin", "method", "inputs", "splits", "seeds", "alpha",
                     *[f"moc_beta_{b}" for b in BETAS], "source_url"])
    writer.writerows(rows)
    atomic_text(out / "reference-comparison.csv", output.getvalue())

    lines = ["# Action anticipation by prediction horizon", "",
             "Scores are mean-over-classes accuracy (%). Each column predicts a fraction of the full video. "
             "Local scores weight each listed split and seed equally.", ""]
    for dataset in datasets:
        lines.extend([f"## {dataset}", "",
                      "| Origin | Method | Observed input | Splits | Seeds | Observed | Predict 10% | 20% | 30% | 50% |",
                      "|---|---|---|---|---|---:|---:|---:|---:|---:|"])
        for name, origin, method, inputs, splits, seeds, alpha, *scores, url in rows:
            if name == dataset:
                values = " | ".join(f"{v:.2f}" for v in scores)
                lines.append(f"| {origin} | {method} | {inputs} | {splits} | {seeds or '—'} | {alpha:.0%} | {values} |")
        lines.append("")
    lines.extend([
        "The RNN reference uses ground-truth actions. Both papers describe 17 fine-grained actions on 50Salads. "
        "This project scores the release’s 19 labels, including action start and end. "
        f"[Abu Farha et al., Table 1]({RNN_PAPER})",
        "",
        "FUTR anticipates from visual features. Its published rows use the CVPR paper’s Table 1. "
        "The authors’ checkpoint README lists different scores and labels its longest prediction column 40%. "
        f"[Gong et al., Table 1]({FUTR_PAPER}) · [Checkpoint README]({FUTR_REPO})",
    ])
    atomic_text(out / "reference-comparison.md", "\n".join(lines) + "\n")
