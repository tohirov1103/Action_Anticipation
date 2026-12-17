"""Segmentation metrics of `eval.py` in github.com/yabufarha/ms-tcn: frame accuracy, edit score
and F1@{10, 25, 50}. Frame accuracy and F1 are pooled over videos, edit is averaged per video."""

import numpy as np

OVERLAPS = (0.1, 0.25, 0.5)


def segments(frames, background=()):
    """(labels, starts, ends) of the segments whose label is not in `background`."""
    frames = np.asarray(frames)
    if not len(frames):
        empty = np.array([], dtype=int)
        return frames, empty, empty
    bounds = np.concatenate([[0], np.flatnonzero(frames[1:] != frames[:-1]) + 1, [len(frames)]])
    keep = [i for i in range(len(bounds) - 1) if frames[bounds[i]] not in background]
    return frames[bounds[keep]], bounds[keep], bounds[np.array(keep, dtype=int) + 1]


def edit_score(predicted, ground_truth, background=()):
    """100 * (1 - normalised Levenshtein distance between the segment label sequences)."""
    p, y = segments(predicted, background)[0], segments(ground_truth, background)[0]
    d = np.zeros((len(p) + 1, len(y) + 1))
    d[:, 0], d[0, :] = np.arange(len(p) + 1), np.arange(len(y) + 1)
    for j in range(1, len(y) + 1):
        for i in range(1, len(p) + 1):
            if y[j - 1] == p[i - 1]:
                d[i, j] = d[i - 1, j - 1]
            else:
                d[i, j] = min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1]) + 1
    return (1 - d[-1, -1] / max(len(p), len(y))) * 100 if max(len(p), len(y)) else 100.


def f_counts(predicted, ground_truth, overlap, background=()):
    """(tp, fp, fn) segment counts at an IoU threshold."""
    p_label, p_start, p_end = segments(predicted, background)
    y_label, y_start, y_end = segments(ground_truth, background)
    tp, fp = 0, 0
    hits = np.zeros(len(y_label), dtype=bool)
    if not len(y_label):
        return 0, len(p_label), 0
    for j in range(len(p_label)):
        intersection = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        iou = intersection / union * (p_label[j] == y_label)
        best = iou.argmax()
        if iou[best] >= overlap and not hits[best]:
            tp += 1
            hits[best] = True
        else:
            fp += 1
    return tp, fp, len(y_label) - hits.sum()


def segmentation_metrics(pairs, background=()):
    """Acc, Edit and F1@overlaps in percent over (predicted, ground truth) frame-label pairs."""
    correct = total = edit = 0
    counts = np.zeros((len(OVERLAPS), 3))
    for predicted, ground_truth in pairs:
        correct += int(np.sum(np.asarray(predicted) == np.asarray(ground_truth)))
        total += len(ground_truth)
        edit += edit_score(predicted, ground_truth, background)
        for s, overlap in enumerate(OVERLAPS):
            counts[s] += f_counts(predicted, ground_truth, overlap, background)
    result = {"acc": 100 * correct / total, "edit": edit / len(pairs)}
    for (tp, fp, fn), overlap in zip(counts, OVERLAPS):
        denominator = 2 * tp + fp + fn
        result[f"f1@{int(overlap * 100)}"] = float(200 * tp / denominator) if denominator else 0.
    return result
