"""End-to-end run on a tiny synthetic dataset in the MS-TCN release layout."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from anticipation import evaluate, train
from anticipation.data import Dataset
from anticipation.examples import build_examples
from anticipation.protocol import ALPHAS, observed_frames
from anticipation.sources import FullVideo, Prefix
from anticipation.train import mix_inputs, to_tensors

CLASSES = ["SIL", "take_bowl", "pour_cereals", "pour_milk", "stir"]


def write_labels(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{CLASSES[c]}\n" for c in frames))


def make_dataset(root, n_videos=10, seed=0):
    """SIL, the four actions in order, SIL; random lengths. Also writes a noisy full-video source
    and a noisy prefix source next to the dataset."""
    rng = np.random.default_rng(seed)
    data = root / "data" / "toy"
    (data / "splits").mkdir(parents=True)
    (data / "mapping.txt").write_text("".join(f"{i} {c}\n" for i, c in enumerate(CLASSES)))
    videos = [f"P{i:02d}_toy" for i in range(n_videos)]
    for video in videos:
        frames = np.concatenate([[c] * int(rng.integers(20, 80)) for c in [0, 1, 2, 3, 4, 0]])
        write_labels(data / "groundTruth" / f"{video}.txt", frames)
        noisy = frames.copy()
        noisy[rng.random(len(frames)) < 0.1] = 2
        write_labels(root / "labels" / "noisy" / f"{video}.txt", noisy)
        for alpha in ALPHAS:
            write_labels(root / "labels" / "prefix" / f"obs{alpha}" / f"{video}.txt",
                         noisy[:observed_frames(len(frames), alpha)])
    (data / "splits" / "train.split1.bundle").write_text("".join(f"{v}.txt\n" for v in videos[:8]))
    (data / "splits" / "test.split1.bundle").write_text("".join(f"{v}.txt\n" for v in videos[8:]))
    return data


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = make_dataset(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_train_then_evaluate(self):
        results = self.root / "results.csv"
        common = ["--data-root", str(self.root / "data"), "--dataset", "toy", "--split", "1",
                  "--epochs", "2", "--hidden", "16", "--n-iterations", "2", "--batch-size", "32",
                  "--runs-dir", str(self.root / "runs"), "--results", str(results), "--device", "cpu"]
        train.main(common + ["--method", "proposed", "--train-source", f"full:{self.root / 'labels' / 'noisy'}",
                             "--p", "0.5"])
        run_dir = self.root / "runs" / "toy" / "split1" / "proposed" / "seed0"
        self.assertTrue((run_dir / "model.pt").exists())
        with self.assertRaises(SystemExit):
            train.main(common + ["--method", "proposed"])

        evaluate.main(["--run-dir", str(run_dir), "--results", str(results), "--device", "cpu",
                       "--eval-source", f"seg=prefix:{self.root / 'labels' / 'prefix'}"])
        with results.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["obs_source"] for r in rows], ["gt"] * 8 + ["seg"] * 8)
        self.assertTrue(all(0 <= float(r["moc"]) <= 100 and r["eval_set"] == "test.split1" for r in rows))
        with np.load(run_dir / "predictions" / "seg__test.split1.npz") as predictions:
            future = predictions["P08_toy/obs0.2-pred0.5"]
        self.assertEqual(len(future), int(0.5 * len(Dataset(self.data).ground_truth("P08_toy"))))

    def test_source_examples_and_mixing(self):
        dataset = Dataset(self.data)
        videos = [f"P{i:02d}_toy" for i in range(8)]
        examples = build_examples(dataset, videos, FullVideo(self.root / "labels" / "noisy", dataset), n_iterations=3)
        self.assertEqual(examples.n_source_fallback, 0)
        np.testing.assert_array_equal(examples.target_label, build_examples(dataset, videos, n_iterations=3).target_label)
        self.assertFalse(np.array_equal(examples.gt.labels, examples.source.labels))

        gt, source = to_tensors(examples.gt, "cpu"), to_tensors(examples.source, "cpu")
        idx = torch.arange(len(examples))
        for use_source, expected in ((False, gt), (True, source)):
            mixed = mix_inputs(gt, source, idx, torch.full((len(examples),), use_source))
            for m, e in zip(mixed, expected):
                torch.testing.assert_close(m, e)

    def test_prefix_source_rejects_other_cuts(self):
        dataset = Dataset(self.data)
        source = Prefix(self.root / "labels" / "prefix", dataset)
        n_frames = len(dataset.ground_truth("P00_toy"))
        self.assertEqual(len(source.observe("P00_toy", observed_frames(n_frames, 0.3), n_frames)),
                         observed_frames(n_frames, 0.3))
        with self.assertRaises(ValueError):
            source.observe("P00_toy", 7, n_frames)


if __name__ == "__main__":
    unittest.main()
