"""Plot paired differences for individual training seeds and the subject-bootstrap interval."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from anticipation.artifacts import require_matching


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = json.loads(args.comparison.read_text())
    records = result.get("per_training_seed", [])
    if not records:
        parser.error("rerun analysis.compare to obtain differences for individual training seeds")
    require_matching(result, {"seeds": [r["seed"] for r in records]}, args.comparison)
    values = [r["difference_points"] for r in records]
    mean = result["difference_points"]
    low, high = result["ci95"]
    if abs(sum(values) / len(values) - mean) > 1e-8 or low > high:
        parser.error("inconsistent paired mean or interval in the comparison")

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "action-anticipation-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 2.0 + .42 * len(values)), layout="constrained")
    positions = list(range(len(values)))
    pooled = len(values) + .6
    for y, value in zip(positions, values):
        ax.scatter(value, y, color="#216781" if value >= 0 else "#a6592a", s=45, zorder=3)
        ax.annotate(f"{value:+.2f}", (value, y), xytext=(7, 0), textcoords="offset points", va="center")
    ax.axhline(len(values) - .15, color="#c9c9c9", linewidth=.8)
    ax.hlines(pooled, low, high, color="#23363c", linewidth=2.5)
    ax.vlines([low, high], pooled - .12, pooled + .12, color="#23363c")
    ax.scatter(mean, pooled, marker="D", s=46, color="#23363c", zorder=3)
    ax.annotate(f"{mean:+.2f}  ({low:+.2f} to {high:+.2f})", (mean, pooled),
                xytext=(0, -17), textcoords="offset points", ha="center", fontsize=9)

    left, right = min(0., low, *values), max(0., high, *values)
    margin = .16 * max(1., right - left)
    ax.set_xlim(left - margin, right + margin)
    ax.set_ylim(pooled + .85, -.65)
    labels = [f"Seed {r['seed']}" for r in records]
    ax.set_yticks(positions + [pooled], labels + ["Mean with 95% interval"])
    ax.axvline(0, color="#747474", linewidth=1)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    splits = ", ".join(map(str, result["splits"]))
    names = {"mstcn": "MS-TCN", "gt": "ground truth"}
    source = names.get(result["source"], result["source"])
    ref = names.get(result["baseline_source"], result["baseline_source"])
    sources = source if source == ref else f"{source} / {ref}"
    dataset = {"50salads": "50Salads", "breakfast": "Breakfast"}.get(result["dataset"], result["dataset"])
    ax.set_title(f"{dataset} · split {splits} · {result['method']} minus {result['baseline']} · {sources} observations", loc="left")
    ax.set_xlabel(f"Difference in mean-over-classes accuracy (percentage points) · {result['bootstrap_unit']} bootstrap")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
