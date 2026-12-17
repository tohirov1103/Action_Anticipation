"""Regression checks for tuning isolation, resumability and statistical comparisons."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from analysis.compare import compare_runs, paired_bootstrap, prediction_counts
from analysis.errors import main as observation_errors
from analysis.report import main as report_results, summary_rows
from anticipation import evaluate, train
from anticipation.artifacts import file_digest, require_matching, stable_seed
from anticipation.corruption import Corrupted, corrupt_segments, error_statistics, fit_profile
from anticipation.data import Dataset, read_bundle, to_segments
from anticipation.examples import build_examples
from anticipation.model import AnticipationRNN
from anticipation.protocol import ALPHAS, BETAS, evaluation_window
from anticipation.sources import FullVideo, smooth_segments
from experiments.run import selection_from_results
from experiments.reproduce import main as reproduce
from experiments.segmenter_stress import segmenter_info
from segmentation.folds import SUBJECT_OF, write_partition
from segmentation.metrics import edit_score, f_counts
from tests.test_pipeline import make_dataset


class IntegrityTest(unittest.TestCase):
    def test_stress_test_checks_segmenter_training_and_exported_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = Dataset(make_dataset(root))
            training = dataset.bundle(1, "train")
            held = dataset.bundle(1, "test")
            prefix = root / "labels/prefix"
            weights = root / "model.pt"
            weights.write_bytes(b"single-stage weights")
            job = {"model": str(root), "model_sha256": file_digest(weights), "bundle_sha256": file_digest(held)}
            (prefix / ".done").write_text(json.dumps({"jobs": [job], "mode": "prefix",
                "mapping_sha256": file_digest(dataset.root / "mapping.txt"), "data_root": str(dataset.root)}))
            config = {"data_root": str(root / "data"), "dataset": "toy", "bundle": str(training),
                      "epochs": 1, "seed": 0, "stages": 1, "sample_rate": 1, "lr": .001}
            settings = root / "config.json"
            settings.write_text(json.dumps(config))
            info = segmenter_info(prefix, dataset, training, held)
            self.assertEqual(info["stages"], 1)
            self.assertEqual(set(info["prefix_frame_accuracy_pct"]), {"0.2", "0.3"})
            settings.write_text(json.dumps({**config, "bundle": str(held)}))
            with self.assertRaisesRegex(ValueError, "different training bundle"):
                segmenter_info(prefix, dataset, training, held)
            settings.write_text(json.dumps(config))
            weights.write_bytes(b"replacement weights")
            with self.assertRaisesRegex(ValueError, "model_sha256"):
                segmenter_info(prefix, dataset, training, held)

    def test_nested_tuning_excludes_holdout_from_every_inner_model(self):
        train_videos = [f"P{s:02d}_cam01_act" for s in range(3, 15)]
        test_videos = ["P99_cam01_act"]
        subject_of = SUBJECT_OF["breakfast"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folds = write_partition(root, train_videos, test_videos, subject_of, 4, 0, 0)
            tuning_test = folds[0]
            tuning_train = sorted(set(train_videos) - set(tuning_test))
            write_partition(root / "tuning", tuning_train, tuning_test, subject_of, 4, 0)
            held = {subject_of(v) for v in tuning_test}
            for bundle in (root / "tuning").glob("train*.bundle"):
                self.assertFalse(held & {subject_of(v) for v in read_bundle(bundle)})

    def test_changed_configuration_rejected(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            require_matching({"stages": 4, "n_iterations": 10}, {"stages": 1}, "test")

    def test_results_are_upserted_and_duplicate_input_is_rejected_by_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            row = dict(zip(evaluate.RESULT_FIELDS, ["toy", 1, "B0", "gt", "test.split1", 0, .2, .1, 10.]))
            evaluate.append_results(path, [row])
            evaluate.append_results(path, [row | {"moc": 20.}])
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]["moc"]), 20.)
            with path.open("a", newline="") as stream:
                csv.DictWriter(stream, fieldnames=evaluate.RESULT_FIELDS).writerow(row)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                summary_rows(path)

    def test_saved_tuning_bundle_is_used_for_reevaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = make_dataset(root)
            holdout = data / "splits" / "holdout.bundle"
            holdout.write_text((data / "splits" / "test.split1.bundle").read_text())
            results = root / "tuning.csv"
            train.main(["--data-root", str(root / "data"), "--dataset", "toy", "--split", "1",
                        "--method", "B0", "--epochs", "1", "--hidden", "8", "--layers", "1",
                        "--n-iterations", "1", "--runs-dir", str(root / "runs"), "--results", str(results),
                        "--test-bundle", str(holdout), "--device", "cpu"])
            run = root / "runs/toy/split1/tuning/B0/seed0"
            evaluate.main(["--run-dir", str(run), "--device", "cpu"])
            with results.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual({r["eval_set"] for r in rows}, {"holdout"})
            self.assertEqual(summary_rows(results), [])
            # Predictions from an overwritten checkpoint must not be used in a comparison.
            (run / "model.pt").write_bytes(b"replaced checkpoint")
            with self.assertRaisesRegex(ValueError, "different model checkpoint"):
                prediction_counts(Dataset(data), read_bundle(holdout), run / "predictions/gt__holdout.npz")


class CorruptionTest(unittest.TestCase):
    def test_isolated_modes_preserve_the_other_property(self):
        for frames, n_classes in (([0, 1, 0, 1], 2), (np.repeat([0, 1, 2, 1, 0], [1, 30, 1, 7, 2]), 5)):
            labels, lengths = to_segments(frames)
            for seed in range(12):
                shifted = corrupt_segments(frames, n_classes, {"boundary_scale": 100}, np.random.default_rng(seed), mode="boundary")
                renamed = corrupt_segments(frames, n_classes, {"swap_probability": 1}, np.random.default_rng(seed), mode="class")
                np.testing.assert_array_equal(to_segments(shifted)[0], labels)
                np.testing.assert_array_equal(to_segments(renamed)[1], lengths)
                self.assertEqual(len(shifted), len(frames))
                if n_classes == 5:
                    self.assertTrue(np.all(to_segments(renamed)[0] != labels))

    def test_old_isolated_profiles_replay_the_original_corruptor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = Dataset(make_dataset(root))
            video = "P00_toy"
            frames = dataset.ground_truth(video)
            params = {"boundary_scale": 50}
            rng = np.random.default_rng(stable_seed(0, video, len(frames)))
            expected = corrupt_segments(frames, dataset.n_classes, params, rng)
            path = root / "old.json"
            path.write_text(json.dumps(dict(schema_version=1, seed=0, mode="boundary", parameters=params,
                                            classes=dataset.classes, fit_videos=[video])))
            np.testing.assert_array_equal(Corrupted(path, dataset).observe(video, len(frames), len(frames)), expected)

    def test_shape_range_and_determinism(self):
        gt = np.repeat([0, 1, 2, 3], [20, 30, 40, 10])
        parameters = dict(boundary_scale=.2, swap_probability=.3, split_rate=1., merge_probability=.1)
        first = corrupt_segments(gt, 4, parameters, np.random.default_rng(4))
        second = corrupt_segments(gt, 4, parameters, np.random.default_rng(4))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, gt.shape)
        self.assertTrue(np.all((first >= 0) & (first < 4)))
        np.testing.assert_array_equal(corrupt_segments(gt, 4, {}, np.random.default_rng(4)), gt)

    def test_profile_is_training_only_and_matches_perfect_segmenter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = Dataset(make_dataset(root))
            videos = ["P00_toy", "P01_toy"]
            profile = fit_profile(dataset, videos, FullVideo(dataset.root / "groundTruth", dataset),
                                  max_prefixes=4, candidates=2)
            self.assertTrue(profile["matched"])
            self.assertEqual(profile["target"]["frame_error"], 0.)
            self.assertGreater(profile["target"]["n_prefixes"], profile["calibration_subset"]["target"]["n_prefixes"])
            path = root / "profile.json"
            path.write_text(json.dumps(profile))
            source = Corrupted(path, dataset)
            np.testing.assert_array_equal(source.observe("P00_toy", 50, 100), dataset.ground_truth("P00_toy")[:50])
            with self.assertRaisesRegex(ValueError, "training-only"):
                source.observe("P08_toy", 50, 100)

    def test_error_statistics_and_smoothing(self):
        gt = np.array([0, 0, 1, 1])
        stats = error_statistics([(np.array([0, 1, 1, 1]), gt)], 2)
        self.assertAlmostEqual(stats["frame_error"], .25)
        self.assertEqual(stats["segment_ratio"], 1.)
        frames = np.repeat([0, 1, 0, 2], [10, 1, 10, 12])
        smooth = smooth_segments(frames, 3)
        self.assertEqual(len(smooth), len(frames))
        self.assertTrue(np.all(smooth[:21] == 0))
        self.assertEqual(edit_score([], []), 100.)
        self.assertEqual(f_counts([1, 1], [], .5), (0, 1, 0))

    def test_prefix_metrics_keep_frame_and_observation_weighting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root)
            path = root / "errors.json"
            observation_errors(["--data-root", str(root / "data"), "--dataset", "toy", "--split", "1",
                                "--mode", "prefix", "--source", f"prefix:{root / 'labels/prefix'}", "--out", str(path)])
            result = json.loads(path.read_text())
            groups = list(result["by_alpha"].values())
            self.assertEqual([g["n_prefixes"] for g in groups], [2, 2])
            self.assertEqual(result["n_frames"], sum(g["n_frames"] for g in groups))
            self.assertAlmostEqual(result["frame_error"], np.average([g["frame_error"] for g in groups],
                                   weights=[g["n_frames"] for g in groups]))
            self.assertAlmostEqual(result["mean_edit_score"], np.mean([g["mean_edit_score"] for g in groups]))
            partial = error_statistics([(np.array([0, 0]), np.array([0, 1]))], 2, include_edit=True)
            self.assertEqual(partial["mean_edit_score"], 50.)


class StatisticsTest(unittest.TestCase):
    def test_paired_seed_variability_is_distinct_from_subject_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = Dataset(make_dataset(root))
            correct = {}
            for video in read_bundle(dataset.bundle(1, "test")):
                labels = dataset.ground_truth(video)
                for a in ALPHAS:
                    for b in BETAS:
                        start, end = evaluation_window(len(labels), a, b)
                        correct[f"{video}/obs{a}-pred{b}"] = labels[start:end]
            wrong = {k: (y + 1) % dataset.n_classes for k, y in correct.items()}
            for seed in (4, 7):
                for method in ("B0", "proposed"):
                    run = root / "runs/toy/split1" / method / f"seed{seed}"
                    (run / "predictions").mkdir(parents=True)
                    (run / "config.json").write_text(json.dumps({"phase": "main"}))
                    exact = (seed == 4) == (method == "proposed")
                    np.savez(run / "predictions/mstcn__test.split1.npz", **(correct if exact else wrong))
                    if method == "B0":
                        np.savez(run / "predictions/gt__test.split1.npz", **correct)
            result = compare_runs(root / "data", root / "runs", "toy", "B0", "proposed", "mstcn",
                                  [1], [4, 7], repeats=25, unit="video")
            self.assertEqual(result["per_training_seed"], [{"seed": 4, "difference_points": 100.},
                                                         {"seed": 7, "difference_points": -100.}])
            self.assertAlmostEqual(result["seed_difference_sd"], np.sqrt(20000))
            np.testing.assert_allclose(result["ci95"], [0., 0.])

    def test_paired_table_uses_the_comparisons_split_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "scores.csv"
            rows = [dict(zip(evaluate.RESULT_FIELDS, ["50salads", split, method, "mstcn", f"test.split{split}",
                        seed, alpha, beta, score + split + seed]))
                    for split in (1, 2) for seed in (0, 1) for method, score in (("B0", 12.), ("B1", 14.))
                    for alpha in (.2, .3) for beta in (.1, .2, .3, .5)]
            evaluate.append_results(path, rows)
            comparison = {"dataset": "50salads", "baseline": "B0", "method": "B1", "source": "mstcn",
                          "baseline_source": "mstcn", "splits": [2], "seeds": [1], "difference_points": 2.,
                          "ci95": [-1., 3.], "bootstrap_unit": "subject", "gap_recovered": None}
            paired = out / "50salads-B1-vs-B0-mstcn.json"
            paired.write_text(json.dumps(comparison))
            args = ["--results", str(path), "--out", str(out), "--paired-dataset", "50salads"]
            report_results(args)
            with (out / "50salads-paired-comparisons.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual((float(row["baseline_moc"]), float(row["method_moc"])), (15., 17.))
            paired.write_text(json.dumps({**comparison, "difference_points": 5.}))
            with self.assertRaisesRegex(ValueError, "disagrees"):
                report_results(args)

    def test_published_table_keeps_horizons_coverage_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "results.csv"
            rows = [dict(zip(evaluate.RESULT_FIELDS, ["breakfast", split, "B0", "gt", f"test.split{split}", seed,
                        a, b, 10 * split + seed + 10 * a + b]))
                    for seed in (0, 2) for split in (1, 3) for a in (.2, .3) for b in (.1, .2, .3, .5)]
            rows.append(dict(zip(evaluate.RESULT_FIELDS, ["breakfast", 1, "B0", "gt", "holdout", 0, .2, .1, 99.])))
            evaluate.append_results(path, rows)
            original = path.read_bytes()
            report_results(["--results", str(path), "--out", str(out), "--published-references"])
            with (out / "reference-comparison.csv").open() as stream:
                comparison = list(csv.DictReader(stream))
            local = [r for r in comparison if r["origin"] == "Local"]
            self.assertEqual(len(local), 2)
            self.assertEqual((local[0]["splits"], local[0]["seeds"]), ("1,3", "0,2"))
            self.assertAlmostEqual(float(local[0]["moc_beta_0.1"]), 23.1)
            futr = [r for r in comparison if r["method"] == "FUTR (2022)"]
            self.assertEqual(float(futr[1]["moc_beta_0.5"]), 25.87)
            self.assertEqual((futr[0]["splits"], futr[0]["seeds"]), ("1,2,3,4", ""))
            self.assertTrue(all(r["source_url"].endswith(".pdf") for r in comparison if r["origin"] == "Published"))
            self.assertEqual(path.read_bytes(), original)

    def test_gap_table_uses_only_paired_official_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "results.csv"
            rows = []
            for split, seed, source, score, bundle in [(1, 0, "gt", 45, "test.split1"),
                    (1, 0, "mstcn", 33, "test.split1"), (2, 0, "gt", 90, "test.split2"),
                    (2, 0, "mstcn", 77, "holdout")]:
                for a in (.2, .3):
                    for b in (.1, .2, .3, .5):
                        rows.append(dict(zip(evaluate.RESULT_FIELDS, ["toy", split, "B0", source, bundle, seed, a, b, score])))
            evaluate.append_results(path, rows)
            report_results(["--results", str(path), "--out", str(out)])
            with (out / "observation-gap.csv").open() as stream:
                gaps = list(csv.DictReader(stream))
            self.assertEqual(len(gaps), 8)
            self.assertEqual({(r["split"], float(r["gap_points"])) for r in gaps}, {("1", 12.)})

    def test_reproduction_publishes_only_completed_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root / "breakfast" / "splits"
            splits.mkdir(parents=True)
            for split in range(1, 5):
                for part in ("train", "test"):
                    (splits / f"{part}.split{split}.bundle").touch()
            results = root / "results.csv"
            opts = ["--data-root", tmp, "--runs-dir", str(root / "runs"), "--results", str(results),
                    "--dataset", "breakfast", "--seeds", "1"]
            def train_split(cmd, check):
                split = int(cmd[cmd.index("--split") + 1])
                path = Path(cmd[cmd.index("--results") + 1])
                self.assertTrue(check)
                if interrupted and split == 3:
                    raise RuntimeError("interrupted training")
                evaluate.append_results(path, [dict(zip(evaluate.RESULT_FIELDS,
                    ["breakfast", split, "B0", "gt", f"test.split{split}", 1, a, b, 50.]))
                    for a in (.2, .3) for b in (.1, .2, .3, .5)])
            with patch("experiments.reproduce.subprocess.run", side_effect=train_split):
                interrupted = True
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    reproduce(opts)
                self.assertFalse(results.exists())
                interrupted = False
                reproduce(opts)
                reproduce(opts)
            with results.open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 32)
            self.assertEqual(summary_rows(results)[0]["mean_moc"], 50.)

    def test_identical_methods_have_zero_paired_interval(self):
        # Two seeds, three videos, eight settings, correct/total, two classes.
        counts = np.ones((2, 3, 8, 2, 2), dtype=np.int64)
        counts[..., 1, :] = 4
        point, draws = paired_bootstrap(counts, counts, ["a", "a", "b"], 40, 0)
        self.assertEqual(point, 0.)
        np.testing.assert_array_equal(draws, np.zeros(40))

    def test_constant_gain_and_unaligned_pairs(self):
        base = np.ones((1, 3, 8, 2, 2), dtype=np.int64)
        base[..., 1, :] = 4
        proposed = base.copy()
        proposed[..., 0, :] = 2
        point, draws = paired_bootstrap(base, proposed, ["a", "b", "c"], 20, 0)
        self.assertAlmostEqual(point, 25.)
        np.testing.assert_allclose(draws, 25.)
        proposed[..., 1, :] = 5
        with self.assertRaises(ValueError):
            paired_bootstrap(base, proposed, ["a", "b", "c"], 10, 0)

    def test_tuning_selection_requires_all_seeds_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tuning.csv"
            rows = []
            for method in ("B0_e1", "B1_p0.5_e1", "proposed_p0.5_e1"):
                for a in (.2, .3):
                    for b in (.1, .2, .3, .5):
                        for source in ("mstcn", "smooth3") if method == "B0_e1" else ("mstcn",):
                            rows.append(dict(zip(evaluate.RESULT_FIELDS,
                                                 ["toy", 1, method, source, "test", 0, a, b, 40.])))
            evaluate.append_results(path, rows)
            chosen = selection_from_results(path, "toy", 1, [0], [.5], [1], [3])
            self.assertEqual(chosen["B2"]["min_frames"], 3)
            self.assertEqual(chosen["in_sample"], {"epochs": 1, "p": .5, "inherited_from": "proposed"})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                selection_from_results(path, "toy", 1, [0, 1], [.5], [1], [3])

    def test_epoch_budget_is_shared_even_when_other_methods_prefer_more_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tuning.csv"
            rows = []
            for epoch in (1, 2):
                for method in (f"B0_e{epoch}", f"B1_p0.5_e{epoch}", f"proposed_p0.5_e{epoch}"):
                    score = (40. if epoch == 1 else 30.) if method.startswith("B0") else (10. if epoch == 1 else 90.)
                    for a in (.2, .3):
                        for b in (.1, .2, .3, .5):
                            for source in ("mstcn", "smooth3") if method.startswith("B0") else ("mstcn",):
                                rows.append(dict(zip(evaluate.RESULT_FIELDS,
                                                     ["toy", 1, method, source, "test", 0, a, b, score])))
            evaluate.append_results(path, rows)
            chosen = selection_from_results(path, "toy", 1, [0], [.5], [1, 2], [3])
            self.assertEqual({settings["epochs"] for settings in chosen.values()}, {1})


class CheckpointTest(unittest.TestCase):
    def test_resumed_training_matches_uninterrupted_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = Dataset(make_dataset(root))
            examples = build_examples(dataset, ["P00_toy", "P01_toy"], n_iterations=1)
            train.seed_everything(5)
            continuous = AnticipationRNN(5, hidden=8, layers=1)
            train.fit(continuous, examples, .5, 2, 4, .001, 5, "cpu")
            train.seed_everything(5)
            resumed = AnticipationRNN(5, hidden=8, layers=1)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            train.fit(resumed, examples, .5, 1, 4, .001, 5, "cpu", checkpoint)
            train.seed_everything(99)
            restarted = AnticipationRNN(5, hidden=8, layers=1)
            train.fit(restarted, examples, .5, 2, 4, .001, 5, "cpu", checkpoint)
            for key, weight in continuous.state_dict().items():
                torch.testing.assert_close(weight, restarted.state_dict()[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
