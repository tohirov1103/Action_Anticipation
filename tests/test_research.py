import csv
import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from analysis import compare, final_study
from anticipation.artifacts import atomic_text, file_digest, write_json
from anticipation.evaluate import RESULT_FIELDS
from anticipation.protocol import ALPHAS, BETAS
from experiments import cross_split, research, run


class ResearchQueueTest(unittest.TestCase):
    def setUp(self):
        self.project = Path.cwd()
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.addCleanup(os.chdir, self.project)
        os.chdir(self.workspace.name)

    def test_waits_for_live_predecessor_and_runs_only_once(self):
        active, waiting, finish = Event(), Event(), Event()
        order = []

        def stage(*args, **kwargs):
            if not active.is_set():
                active.set()
                self.assertTrue(finish.wait(10))

        def message(line, **kwargs):
            if line.startswith("Waiting for the active cross-split"):
                waiting.set()

        with patch.object(run, "main", side_effect=stage), patch.object(research, "first_splits"), \
             patch.object(cross_split, "print", side_effect=message, create=True), \
             patch.object(final_study, "analysis_inputs", return_value=[]), \
             patch.object(research, "publish_stage", side_effect=lambda dest, *args: order.append(dest.name)), \
             ThreadPoolExecutor(2) as pool:
            predecessor = pool.submit(cross_split.main)
            try:
                self.assertTrue(active.wait(5))
                worker = pool.submit(research.main)
                self.assertTrue(waiting.wait(5))
                research.main()
                self.assertEqual(order, [])
            finally:
                finish.set()
            predecessor.result(timeout=5)
            worker.result(timeout=5)
        self.assertEqual(order, ["analysis", "release"])

    def test_failed_stage_is_retryable_and_frozen_files_are_verified(self):
        path = Path("run.csv")
        path.write_text("original")
        destination = Path("report")

        def interrupted(stage):
            (stage / "partial").touch()
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            research.publish_stage(destination, [path], interrupted)
        self.assertFalse(destination.exists())
        research.publish_stage(destination, [path], lambda stage: (stage / "table").write_text("good"))
        research.publish_stage(destination, [path], lambda stage: self.fail("repeated a finished stage"))
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "frozen"):
            research.publish_stage(destination, [path], interrupted)
        path.write_text("original")
        (destination / "table").write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "frozen"):
            research.publish_stage(destination, [path], interrupted)

    def test_first_split_selections_survive_restart_and_mismatch_blocks_followers(self):
        def fake_run(options, *, queued):
            self.assertTrue(queued)
            name = options[options.index("--dataset") + 1]
            if "tuning" in options:
                write_json(Path("results/benchmark/selections") / name / "split1.json", {"dataset": name})

        with patch.object(run, "main", side_effect=fake_run) as start:
            research.first_splits()
            self.assertEqual(start.call_count, 3)
            research.first_splits()
            self.assertEqual(start.call_count, 4)
            selected, _, _ = final_study.study_files("breakfast", 1)
            write_json(selected, {"changed": True})
            with patch.object(cross_split, "main") as next_stage, self.assertRaisesRegex(ValueError, "differs"):
                research.main()
            next_stage.assert_not_called()

    def populate(self, name, split, writer):
        dataset = Path("data") / name
        atomic_text(dataset / "mapping.txt", "0 a\n1 b\n")
        video = f"P0{split}_toy" if name == "breakfast" else f"rgb-0{split}-1"
        atomic_text(dataset / "groundTruth" / f"{video}.txt", "a\n" * 100)
        bundle = dataset / f"splits/test.split{split}.bundle"
        atomic_text(bundle, f"{video}.txt\n")
        train_bundle = dataset / f"splits/train.split{split}.bundle"
        atomic_text(train_bundle, "other.txt\n")
        selection, tuning, main = final_study.study_files(name, split)
        chosen = {m: {"p": 1., "epochs": 2} for m in final_study.METHODS}
        chosen["B2"]["min_frames"] = 3
        write_json(selection, {"dataset": name, "split": split, "tuning_seeds": [0], "chosen": chosen,
                               "corruption_matched": True})
        for path in (tuning, main):
            matches = (name, split, path) != ("breakfast", 2, main)
            write_json(path, {"target": {"frame_error": .2, "segment_ratio": 1.1},
                              "achieved": {"frame_error": .2 if matches else .5, "segment_ratio": 1.1},
                              "tolerances": {"frame_error": .03, "segment_ratio": .15}, "matched": matches})
        for method in final_study.METHODS:
            directory = final_study.RUNS / name / f"split{split}" / method / "seed0"
            root = Path("labels") / name
            predicted = f"prefix:{root}/mstcn/split{split}"
            if method == "B2":
                predicted = f"smooth:3:{predicted}"
            train_source = {"B1": f"corrupt:{main}", "proposed": f"cuts:{root}/oof_cuts/split{split}",
                            "in_sample": f"cuts:{root}/in_sample_cuts/split{split}"}.get(method, "gt")
            write_json(directory / "config.json", {"phase": "main", "dataset": name, "split": split,
                       "method": method, "seed": 0, "epochs": 2, "p": 1, "test_bundle": None,
                       "test_bundle_sha256": file_digest(bundle), "train_bundle": None,
                       "train_bundle_sha256": file_digest(train_bundle), "train_source": train_source,
                       "eval_source": ["gt", f"mstcn={predicted}"]})
            model = directory / "model.pt"
            model.write_bytes(b"test fixture")
            for source in ("gt", "mstcn"):
                path = directory / "predictions" / f"{source}__{bundle.stem}.npz"
                write_json(path.with_suffix(".json"), {"classes": ["a", "b"], "model_sha256": file_digest(model),
                           "source": "gt" if source == "gt" else predicted, "bundle_sha256": file_digest(bundle)})
                label = int(source == "mstcn" and method != "proposed")
                grid = {}
                for a in ALPHAS:
                    for b in BETAS:
                        grid[f"{video}/obs{a}-pred{b}"] = np.full(int(b * 100), label)
                        writer.writerow([name, split, method, source, bundle.stem, 0, a, b, 100 * (1 - label)])
                np.savez(path, **grid)

    def test_complete_analysis_to_review_zip_and_refusal_of_incomplete_evidence(self):
        for path in ("experiments/PROTOCOL.md", "experiments/REPRODUCE.md", "experiments/50salads-gpu.ipynb", "experiments/research.py",
                     "pyproject.toml", "requirements.txt"):
            Path(path).parent.mkdir(exist_ok=True)
            shutil.copyfile(self.project / path, path)
        splits = {"breakfast": [1, 2], "50salads": [1, 2]}
        with patch.object(final_study, "SPLITS", splits), patch.object(final_study, "SEEDS", [0]):
            for split, root in enumerate((final_study.REPLICATION, final_study.REMAINING), start=1):
                root.mkdir(parents=True)
                with (root / "results.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(RESULT_FIELDS)
                    for dataset in splits:
                        self.populate(dataset, split, writer)
            original_compare = compare.compare_runs
            with patch.object(research, "first_splits"), patch.object(cross_split, "main"), \
                 patch.object(compare, "compare_runs", side_effect=lambda *args: original_compare(*args, repeats=10)), \
                 patch.object(research, "subprocess") as test_process, redirect_stdout(io.StringIO()):
                research.main()
                research.main()
            test_process.run.assert_called_once()
            analysis = research.FINAL / "analysis"
            self.assertEqual(len((analysis / "results.csv").read_text().splitlines()), 321)
            self.assertTrue((analysis / "breakfast-demo.svg").exists())
            with zipfile.ZipFile(research.FINAL / "release/study.zip") as archive:
                self.assertIsNone(archive.testzip())
                report = archive.read("reference/final/release/REPORT.md").decode()
                self.assertIn("All four primary intervals clear zero", report)
                self.assertIn("breakfast split 2 (main)", report)
                self.assertIn("reference/final/analysis/50salads-seed-effects.svg", archive.namelist())
                self.assertIn("experiments/research.py", archive.namelist())
                self.assertFalse(any("demo.svg" in name or name.endswith((".npz", ".pt")) for name in archive.namelist()))
            partitions = {name: [1] for name in splits}
            root = final_study.REPLICATION
            csv_path = root / "results.csv"
            before = csv_path.read_text().splitlines(keepends=True)
            csv_path.write_text("".join(before[:-1]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                final_study.verify_scores(root, partitions, csv.writer(io.StringIO()))
            duplicate = before[-1].replace(",0.3,", ",0.30,")
            csv_path.write_text("".join(before + [duplicate]))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                final_study.verify_scores(root, partitions, csv.writer(io.StringIO()))
            csv_path.write_text("".join(before))
            meta = next(final_study.RUNS.glob("breakfast/split1/B0/seed0/predictions/mstcn*.json"))
            write_json(meta, json.loads(meta.read_text()) | {"source": "gt"})
            with self.assertRaisesRegex(ValueError, "source"):
                final_study.verify_scores(root, partitions, csv.writer(io.StringIO()))
