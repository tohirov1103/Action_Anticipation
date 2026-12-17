"""Folds, MS-TCN and segmentation metrics against the original code
(github.com/yabufarha/ms-tcn), and the hand-over of segmenter labels to the anticipator."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from anticipation.data import Dataset, read_bundle, to_segments
from anticipation.examples import build_examples, cut_lengths, cut_points
from anticipation.protocol import ALPHAS, observed_frames
from anticipation.sources import Cuts, FullVideo, Prefix
from experiments.checkpoint_validation import validate as validate_checkpoint
from segmentation import folds, run_split
from segmentation.metrics import edit_score, f_counts
from segmentation.model import MultiStageModel, mstcn_loss
from segmentation.predict import load_model, segment
from segmentation.train import main as train_segmenter
from segmentation.verify_cuts import inspect_export


# ---- Python 3 transcriptions of the original model.py and eval.py -----------------------------

class OriginalMultiStageModel(nn.Module):
    def __init__(self, num_stages, num_layers, num_f_maps, dim, num_classes):
        super().__init__()
        self.stage1 = OriginalSingleStageModel(num_layers, num_f_maps, dim, num_classes)
        self.stages = nn.ModuleList([copy.deepcopy(OriginalSingleStageModel(num_layers, num_f_maps, num_classes, num_classes)) for s in range(num_stages-1)])

    def forward(self, x, mask):
        out = self.stage1(x, mask)
        outputs = out.unsqueeze(0)
        for s in self.stages:
            out = s(F.softmax(out, dim=1) * mask[:, 0:1, :], mask)
            outputs = torch.cat((outputs, out.unsqueeze(0)), dim=0)
        return outputs


class OriginalSingleStageModel(nn.Module):
    def __init__(self, num_layers, num_f_maps, dim, num_classes):
        super().__init__()
        self.conv_1x1 = nn.Conv1d(dim, num_f_maps, 1)
        self.layers = nn.ModuleList([copy.deepcopy(OriginalDilatedResidualLayer(2 ** i, num_f_maps, num_f_maps)) for i in range(num_layers)])
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x, mask):
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out, mask)
        out = self.conv_out(out) * mask[:, 0:1, :]
        return out


class OriginalDilatedResidualLayer(nn.Module):
    def __init__(self, dilation, in_channels, out_channels):
        super().__init__()
        self.conv_dilated = nn.Conv1d(in_channels, out_channels, 3, padding=dilation, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout()

    def forward(self, x, mask):
        out = F.relu(self.conv_dilated(x))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return (x + out) * mask[:, 0:1, :]


def original_loss(predictions, batch_target, mask, num_classes):
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    mse = nn.MSELoss(reduction='none')
    loss = 0
    for p in predictions:
        loss += ce(p.transpose(2, 1).contiguous().view(-1, num_classes), batch_target.view(-1))
        loss += 0.15*torch.mean(torch.clamp(mse(F.log_softmax(p[:, :, 1:], dim=1), F.log_softmax(p.detach()[:, :, :-1], dim=1)), min=0, max=16)*mask[:, :, 1:])
    return loss


def original_get_labels_start_end_time(frame_wise_labels, bg_class=["background"]):
    labels = []
    starts = []
    ends = []
    last_label = frame_wise_labels[0]
    if frame_wise_labels[0] not in bg_class:
        labels.append(frame_wise_labels[0])
        starts.append(0)
    for i in range(len(frame_wise_labels)):
        if frame_wise_labels[i] != last_label:
            if frame_wise_labels[i] not in bg_class:
                labels.append(frame_wise_labels[i])
                starts.append(i)
            if last_label not in bg_class:
                ends.append(i)
            last_label = frame_wise_labels[i]
    if last_label not in bg_class:
        ends.append(i + 1)
    return labels, starts, ends


def original_levenstein(p, y, norm=False):
    m_row = len(p)
    n_col = len(y)
    D = np.zeros([m_row+1, n_col+1], float)
    for i in range(m_row+1):
        D[i, 0] = i
    for i in range(n_col+1):
        D[0, i] = i
    for j in range(1, n_col+1):
        for i in range(1, m_row+1):
            if y[j-1] == p[i-1]:
                D[i, j] = D[i-1, j-1]
            else:
                D[i, j] = min(D[i-1, j] + 1, D[i, j-1] + 1, D[i-1, j-1] + 1)
    if norm:
        score = (1 - D[-1, -1]/max(m_row, n_col)) * 100
    else:
        score = D[-1, -1]
    return score


def original_edit_score(recognized, ground_truth, norm=True, bg_class=["background"]):
    P, _, _ = original_get_labels_start_end_time(recognized, bg_class)
    Y, _, _ = original_get_labels_start_end_time(ground_truth, bg_class)
    return original_levenstein(P, Y, norm)


def original_f_score(recognized, ground_truth, overlap, bg_class=["background"]):
    p_label, p_start, p_end = original_get_labels_start_end_time(recognized, bg_class)
    y_label, y_start, y_end = original_get_labels_start_end_time(ground_truth, bg_class)
    tp = 0
    fp = 0
    hits = np.zeros(len(y_label))
    for j in range(len(p_label)):
        intersection = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        IoU = (1.0*intersection / union)*([p_label[j] == y_label[x] for x in range(len(y_label))])
        idx = np.array(IoU).argmax()
        if IoU[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
    fn = len(y_label) - sum(hits)
    return float(tp), float(fp), float(fn)


def random_frames(rng, n, n_classes=5, max_len=40):
    frames = []
    while len(frames) < n:
        frames += [int(rng.integers(n_classes))] * int(rng.integers(1, max_len))
    return np.array(frames[:n])


# ---- tests --------------------------------------------------------------------------------------

class ReferenceTest(unittest.TestCase):
    def test_model_and_loss_match_original(self):
        torch.manual_seed(0)
        ours = MultiStageModel(num_classes=6, num_stages=3, num_layers=4, num_f_maps=8, dim=20).eval()
        original = OriginalMultiStageModel(3, 4, 8, 20, 6).eval()
        original.load_state_dict(ours.state_dict())  # same module names
        x = torch.randn(1, 20, 57)
        mask = torch.ones(1, 6, 57)
        torch.testing.assert_close(ours(x), original(x, mask))
        target = torch.randint(6, (1, 57))
        torch.testing.assert_close(mstcn_loss(ours(x), target), original_loss(original(x, mask), target, mask, 6))

    def test_metrics_match_original_eval(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            gt = random_frames(rng, 300)
            predicted = gt.copy()
            predicted[rng.random(300) < 0.1] = rng.integers(5)
            self.assertAlmostEqual(edit_score(predicted, gt), original_edit_score(list(predicted), list(gt)))
            for overlap in (0.1, 0.25, 0.5):
                self.assertEqual(tuple(map(float, f_counts(predicted, gt, overlap))),
                                 original_f_score(list(predicted), list(gt), overlap))


class FoldsTest(unittest.TestCase):
    def test_subject_disjoint_and_balanced(self):
        rng = np.random.default_rng(0)
        train = [f"P{s:02d}_cam{c:02d}_P{s:02d}_act{a}" for s in range(3, 42)
                 for c in range(int(rng.integers(1, 4))) for a in range(int(rng.integers(5, 11)))]
        test = [f"P{s:02d}_cam01_P{s:02d}_act0" for s in range(42, 55)]
        subject_of = folds.SUBJECT_OF["breakfast"]
        groups = folds.group_by_subject(train, subject_of)
        fold_videos = [[v for s in fold for v in groups[s]] for fold in folds.make_folds(train, subject_of, 4, 0)]
        self.assertEqual(folds.check_folds(train, test, fold_videos, subject_of), [])
        sizes = [len(f) for f in fold_videos]
        self.assertLessEqual(max(sizes) - min(sizes), max(len(v) for v in groups.values()))

    def test_leakage_is_reported(self):
        subject_of = folds.SUBJECT_OF["breakfast"]
        train = ["P03_cam01_P03_tea", "P03_cam02_P03_tea", "P04_cam01_P04_tea"]
        self.assertTrue(folds.check_folds(train, [], [[train[0]], train[1:]], subject_of))   # P03 split across folds
        self.assertTrue(folds.check_folds(train, ["P04_cam02_P04_milk"], [train[:2], train[2:]], subject_of))
        self.assertTrue(folds.check_folds(train, [], [train[:1], train[2:]], subject_of))    # video missing


class CheckpointValidationTest(unittest.TestCase):
    def test_isolated_preview_replays_completed_weights_and_rejects_wrong_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "breakfast"
            for folder in ("groundTruth", "features", "splits"):
                (data / folder).mkdir(parents=True)
            (data / "mapping.txt").write_text("0 idle\n1 stir\n")
            train, held, official_test = "P01_tea", "P02_tea", "P03_tea"
            rng = np.random.default_rng(42)
            for video in (train, held):
                (data / "groundTruth" / f"{video}.txt").write_text("idle\nstir\n" * 50)
                np.save(data / "features" / f"{video}.npy", rng.normal(size=(2048, 100)).astype("float32"))
            dataset = Dataset(data)
            folds.write_bundle(dataset.bundle(1, "train"), [train, held])
            folds.write_bundle(dataset.bundle(1, "test"), [official_test])
            folds.write_bundle(root / "train.bundle", [train])
            folds.write_bundle(root / "test.bundle", [held])
            model_dir = root / "segmenter"
            train_segmenter(["--dataset", "breakfast", "--data-root", str(root), "--bundle", str(root / "train.bundle"),
                             "--out", str(model_dir), "--epochs", "1", "--stages", "1", "--device", "cpu"])
            output = root / "diagnostics"
            # The diagnostic only needs the resumable checkpoint.
            (model_dir / "model.pt").unlink()
            with patch("experiments.checkpoint_validation.score", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    validate_checkpoint(dataset, 1, root, model_dir, output, "cpu")
            self.assertEqual(list(output.iterdir()), [])
            dest = validate_checkpoint(dataset, 1, root, model_dir, output, "cpu")
            report = json.loads((dest / "report.json").read_text())
            self.assertEqual((report["epoch"], report["validation_prefixes"]), (1, 2))
            snapshot = load_model(dest / "model", dataset.n_classes, "cpu").eval()
            features = np.load(data / "features" / f"{held}.npy")
            for alpha in ALPHAS:
                t = observed_frames(100, alpha)
                actual = dataset.read_labels(dest / "prefix" / f"obs{alpha}" / f"{held}.txt")
                np.testing.assert_array_equal(actual, segment(snapshot, features[:, :t], 1, "cpu"))
            with self.assertRaises(FileExistsError):
                validate_checkpoint(dataset, 1, root, model_dir, output, "cpu")
            saved = torch.load(model_dir / "checkpoint.pt", weights_only=True)
            torch.save(saved | {"videos": [held]}, model_dir / "checkpoint.pt")
            with self.assertRaisesRegex(ValueError, "Checkpoint training videos"):
                validate_checkpoint(dataset, 1, root, model_dir, output, "cpu")
            folds.write_bundle(root / "test.bundle", [official_test])
            with self.assertRaisesRegex(ValueError, "Invalid tuning holdout"):
                validate_checkpoint(dataset, 1, root, model_dir, output, "cpu")


class HandOverTest(unittest.TestCase):
    """run_split on a tiny random dataset; the anticipator must read every exported layout."""

    def test_run_split_exports_read_by_anticipator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data" / "breakfast"
            (data / "splits").mkdir(parents=True)
            (data / "features").mkdir()
            (data / "mapping.txt").write_text("".join(f"{i} c{i}\n" for i in range(5)))
            rng = np.random.default_rng(0)
            videos = [f"P{s:02d}_cam01_P{s:02d}_tea" for s in range(3, 11)]
            for video in videos:
                frames = random_frames(rng, int(rng.integers(120, 200)))
                (data / "groundTruth").mkdir(exist_ok=True)
                (data / "groundTruth" / f"{video}.txt").write_text("".join(f"c{c}\n" for c in frames))
                np.save(data / "features" / f"{video}.npy", rng.standard_normal((2048, len(frames))).astype(np.float32))
            (data / "splits" / "train.split1.bundle").write_text("".join(f"{v}.txt\n" for v in videos[:6]))
            (data / "splits" / "test.split1.bundle").write_text("".join(f"{v}.txt\n" for v in videos[6:]))

            folds.main(["--data-root", str(root / "data"), "--dataset", "breakfast", "--k", "2",
                        "--out", str(root / "folds")])
            args = ["--data-root", str(root / "data"), "--dataset", "breakfast", "--split", "1",
                    "--folds", str(root / "folds"), "--models", str(root / "models"),
                    "--labels", str(root / "labels"), "--epochs", "1", "--n-iterations", "3", "--device", "cpu"]
            predict_video = run_split.predict
            run_split.main(args + ["--regime", "cuts", "--in-sample-only", "--folds", str(root / "absent")])
            in_sample = root / "labels/breakfast/in_sample_cuts/split1"
            self.assertTrue((in_sample / ".done").is_file())
            self.assertFalse((root / "models/breakfast/split1/fold0").exists())
            self.assertFalse((root / "labels/breakfast/mstcn").exists())
            run_split.main(args + ["--models-only"])
            for name in ("full", "fold0", "fold1"):
                self.assertTrue((root / "models/breakfast/split1" / name / "model.pt").is_file())
            self.assertFalse((root / "labels/breakfast/mstcn").exists())
            started = []
            def interrupt_second_video(model, dataset, members, mode, out, *options):
                if mode == "cuts" and out.parent.name == "oof_cuts":
                    started.extend(members)
                    if len(started) == 2:
                        raise InterruptedError("simulated interruption during cut export")
                return predict_video(model, dataset, members, mode, out, *options)

            with patch.object(run_split, "predict", side_effect=interrupt_second_video), \
                 patch.object(run_split.train_cli, "main", side_effect=AssertionError("retrained precomputed model")):
                with self.assertRaises(InterruptedError):
                    run_split.main(args)
            partial = root / "labels/breakfast/oof_cuts/split1"
            self.assertTrue((partial / ".progress.json").exists())
            self.assertFalse((partial / ".done").exists())
            # Changing cut locations must never reuse the partial export.
            with self.assertRaisesRegex(ValueError, "incompatible"):
                run_split.main(args + ["--n-iterations", "2"])
            with patch.object(run_split, "predict", wraps=predict_video) as resumed:
                run_split.main(args)
            self.assertFalse(any(call.args[4] == in_sample for call in resumed.call_args_list))
            retried = [v for call in resumed.call_args_list if call.args[4] == partial for v in call.args[2]]
            self.assertNotIn(started[0], retried)
            self.assertIn(started[1], retried)
            self.assertFalse((partial / ".progress.json").exists())
            run_split.main(args)  # everything is skipped the second time

            dataset = Dataset(data)
            labels = root / "labels" / "breakfast"
            train_videos, test_videos = videos[:6], videos[6:]
            for name in ("mstcn", "mstcn_whole", "in_sample", "oof", "tune", "oof_cuts", "in_sample_cuts"):
                self.assertTrue((labels / name / "split1" / ".done").exists(), name)

            prefix = Prefix(labels / "mstcn" / "split1", dataset)
            for video in test_videos:
                n = len(dataset.ground_truth(video))
                for alpha in ALPHAS:
                    self.assertEqual(len(prefix.observe(video, observed_frames(n, alpha), n)), observed_frames(n, alpha))
            n_empty_cuts = sum(cuts[0] == 0 for v in train_videos
                               for cuts in cut_lengths(to_segments(dataset.ground_truth(v))[1], 3))
            for name, source in (("oof", FullVideo), ("oof_cuts", Cuts), ("in_sample_cuts", Cuts)):
                examples = build_examples(dataset, train_videos, source(labels / name / "split1", dataset), n_iterations=3)
                self.assertEqual(examples.n_source_fallback, n_empty_cuts)
            self.assertEqual(sorted(p.stem for p in (labels / "oof" / "split1").glob("*.txt")), sorted(train_videos))
            tune_fold = read_bundle(root / "folds" / "breakfast" / "split1" / "fold0.bundle")
            self.assertEqual(sorted(p.stem for p in (labels / "tune" / "split1" / "obs0.2").glob("*.txt")), sorted(tune_fold))
            with np.load(labels / "oof_cuts" / "split1" / f"{train_videos[0]}.npz") as f:
                self.assertEqual(sorted(map(int, f.files)), cut_points(dataset.ground_truth(train_videos[0]), 3))
            for kind in ("oof", "in_sample"):
                checked = inspect_export(dataset, 1, "main", kind, labels / f"{kind}_cuts/split1", root / "folds", "cpu")
                self.assertEqual(checked["n_videos"], len(train_videos))
                self.assertEqual(checked["n_prefixes"], sum(len(cut_points(dataset.ground_truth(v), 3)) for v in train_videos))
            # A valid model and valid hashes can still belong to the wrong training fold.
            marker = partial / ".done"
            manifest = json.loads(marker.read_text())
            first, second = manifest["jobs"]
            first.update({key: second[key] for key in ("model", "model_sha256")})
            marker.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "training videos differ"):
                inspect_export(dataset, 1, "main", "oof", partial, root / "folds", "cpu")


if __name__ == "__main__":
    unittest.main()
