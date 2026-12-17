"""Observe-alpha / predict-beta protocol and MoC accuracy, as in `main.py` and `eval.py` of
the original code (github.com/yabufarha/anticipating-activities).

Shared by the whole team: observed and scored frames must come from these functions everywhere.
"""

import numpy as np

ALPHAS = (0.2, 0.3)
BETAS = (0.1, 0.2, 0.3, 0.5)


def observed_frames(n_frames, alpha):
    """Number of observed frames: the first int(alpha * N)."""
    return int(alpha * n_frames)


def predicted_frames(n_frames, beta):
    """Prediction horizon: int(beta * N) frames, relative to the full video length."""
    return int(beta * n_frames)


def evaluation_window(n_frames, alpha, beta):
    """Frames [start, end) scored for one (alpha, beta) setting."""
    start = observed_frames(n_frames, alpha)
    return start, min(start + predicted_frames(n_frames, beta), n_frames)


def class_counts(ground_truth, predicted, n_classes):
    """Per-class (correct, total) frame counts of aligned future frames."""
    ground_truth, predicted = np.asarray(ground_truth), np.asarray(predicted)
    if ground_truth.ndim != 1 or ground_truth.shape != predicted.shape:
        raise ValueError("ground truth and predictions must be aligned one-dimensional arrays")
    if not np.issubdtype(ground_truth.dtype, np.integer) or not np.issubdtype(predicted.dtype, np.integer):
        raise ValueError("class ids must be integers")
    if any(np.any((x < 0) | (x >= n_classes)) for x in (ground_truth, predicted)):
        raise ValueError("class id outside mapping")
    correct = np.bincount(ground_truth[ground_truth == predicted], minlength=n_classes)
    return correct, np.bincount(ground_truth, minlength=n_classes)


def mean_over_classes(correct, total):
    """MoC accuracy in percent from per-class counts summed over all videos: per-class accuracy
    averaged over the classes that occur in the ground truth, as `eval.py` computes it."""
    present = total > 0
    if not np.any(present):
        raise ValueError("no scored ground-truth frames")
    return 100.0 * float(np.mean(correct[present] / total[present]))
