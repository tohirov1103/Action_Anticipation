"""Plot segmentation error statistics from one or more analysis.errors JSON files."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs=2, metavar=("LABEL", "STATS_JSON"), action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    groups = []
    identity = None
    for label, path in args.series:
        stats = json.loads(Path(path).read_text())
        current = (stats["dataset"], stats["split"], stats["classes"])
        if identity is not None and current != identity:
            parser.error("all series must use the same dataset, official split number and class mapping")
        identity = current
        if "mean_edit_score" not in stats:
            parser.error(f"rerun analysis.errors for {path} to calculate edit scores")
        if stats.get("by_alpha"):
            for alpha, values in sorted(stats["by_alpha"].items(), key=lambda pair: float(pair[0])):
                groups.append((f"{label} · {float(alpha):.0%} observed", values))
        else:
            groups.append((label, stats))

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "action-anticipation-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(12, 1.8 + .48 * len(groups)), sharey=True, layout="constrained")
    fig.suptitle(f"{identity[0]} split {identity[1]} · segmentation of observed frames", fontweight="bold")
    metrics = [("Frame error (%)", "frame_error", 100), ("Edit score (%)", "mean_edit_score", 1),
               ("Final-frame error (%)", "last_frame_error", 100), ("Segments / GT", "segment_ratio", 1)]
    positions = list(range(len(groups)))
    for ax, (title, key, factor) in zip(axes, metrics):
        values = [stats[key] * factor for _, stats in groups]
        bars = ax.barh(positions, values, color="#28657c", height=.53)
        ax.bar_label(bars, fmt="%.2f" if key == "segment_ratio" else "%.1f", padding=3, fontsize=9)
        ax.set_title(title, fontsize=10)
        if key == "segment_ratio":
            ax.axvline(1, color="#605950", linestyle="--", linewidth=1)
            ax.set_xlim(0, max(1, *values) * 1.32)
        else:
            ax.set_xlim(0, 118)
            ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(positions, [f"{label}\n{stats['n_prefixes']:,} observations" for label, stats in groups])
    axes[0].invert_yaxis()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
