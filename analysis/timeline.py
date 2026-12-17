"""Export a labelled GT/prediction timeline as a standalone SVG or PNG figure."""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

from anticipation.data import Dataset, to_segments
from anticipation.protocol import evaluation_window


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--alpha", type=float, default=.2)
    parser.add_argument("--beta", type=float, default=.5)
    parser.add_argument("--prediction", action="append", required=True, help="NAME=archive.npz; repeat for several methods")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "action-anticipation-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    dataset = Dataset(Path(args.data_root) / args.dataset)
    gt = dataset.ground_truth(args.video)
    start, end = evaluation_window(len(gt), args.alpha, args.beta)
    rows = [("Ground truth", gt[start:end])]
    for spec in args.prediction:
        name, path = spec.split("=", 1)
        with np.load(path) as f:
            frames = f[f"{args.video}/obs{args.alpha}-pred{args.beta}"]
        if len(frames) < end - start:
            raise ValueError(f"{path}: truncated prediction")
        rows.append((name, frames[:end - start]))
    colours = plt.get_cmap("turbo", dataset.n_classes)
    fig, ax = plt.subplots(figsize=(12, 1.2 + .6 * len(rows)))
    present = set()
    for i, (name, frames) in enumerate(rows):
        labels, lengths = to_segments(frames)
        present.update(labels.tolist())
        x = start
        for label, length in zip(labels, lengths):
            ax.broken_barh([(x / len(gt), length / len(gt))], (i - .3, .6), facecolors=colours(int(label)))
            x += length
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(start / len(gt), end / len(gt))
    ax.set_xlabel("Fraction of complete video")
    ax.set_title(f"{args.video}: observe {args.alpha:.0%}, predict {args.beta:.0%}")
    ax.legend(handles=[Patch(color=colours(i), label=dataset.classes[i]) for i in sorted(present)],
              loc="upper center", bbox_to_anchor=(.5, -.32), ncol=4, frameon=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(args.out)


if __name__ == "__main__":
    main()
