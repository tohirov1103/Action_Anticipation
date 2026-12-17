"""Per-class accuracy and per-video action/duration diagnostics from one prediction archive."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from anticipation.artifacts import atomic_text
from anticipation.data import Dataset, read_bundle, to_segments
from anticipation.protocol import ALPHAS, BETAS, class_counts, evaluation_window


def export_failures(run_dir, source, out):
    run_dir, out = Path(run_dir), Path(out)
    config = json.loads((run_dir / "config.json").read_text())
    dataset = Dataset(Path(config["data_root"]) / config["dataset"])
    bundle = Path(config.get("test_bundle") or dataset.bundle(config["split"], "test"))
    videos = read_bundle(bundle)
    cases, classes = [], []
    with np.load(run_dir / "predictions" / f"{source}__{bundle.stem}.npz") as predictions:
        for alpha in ALPHAS:
            for beta in BETAS:
                correct = np.zeros(dataset.n_classes, dtype=np.int64)
                total = correct.copy()
                for video in videos:
                    gt = dataset.ground_truth(video)
                    start, end = evaluation_window(len(gt), alpha, beta)
                    future = predictions[f"{video}/obs{alpha}-pred{beta}"][:end - start]
                    target = gt[start:end]
                    c, t = class_counts(target, future, dataset.n_classes)
                    correct += c
                    total += t
                    y_labels, y_lengths = to_segments(target)
                    p_labels, p_lengths = to_segments(future)
                    visible = len(y_labels) > 1 and len(p_labels) > 1
                    cases.append(dict(video=video, alpha=alpha, beta=beta,
                                      frame_accuracy=100 * float(np.mean(target == future)),
                                      first_future_class_correct=int(target[0] == future[0]),
                                      next_action_correct=int(y_labels[1] == p_labels[1]) if visible else "",
                                      first_boundary_error_frames=int(p_lengths[0] - y_lengths[0]) if visible else "",
                                      gt_segments=len(y_labels), predicted_segments=len(p_labels)))
                classes.extend(dict(alpha=alpha, beta=beta, class_name=name, correct=int(correct[i]),
                                    total=int(total[i]), accuracy=100 * correct[i] / total[i] if total[i] else "")
                               for i, name in enumerate(dataset.classes))
    for name, rows in (("failures", sorted(cases, key=lambda r: r["frame_accuracy"])), ("per_class", classes)):
        content = io.StringIO(newline="")
        writer = csv.DictWriter(content, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(out / f"{name}.csv", content.getvalue())
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--source", default="mstcn")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    cases = export_failures(args.run_dir, args.source, args.out)
    print(f"Wrote {len(cases)} cases and per-class scores to {args.out}; blank transition fields are censored horizons.")


if __name__ == "__main__":
    main()
