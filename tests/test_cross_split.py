"""Check the handoff from a live runner without starting benchmark training."""

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

from anticipation.artifacts import write_json
from experiments import cross_split, run


class CrossSplitTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(workspace.name)

    def test_live_handoff_runs_each_stage_once(self):
        running, waiting, finish = Event(), Event(), Event()
        calls = []

        def experiment(args):
            calls.append((args.dataset, args.splits, args.phase, args.seeds, args.output))
            if len(calls) == 1:
                running.set()
                self.assertTrue(finish.wait(10))
            write_json(run.completion_plan(args), {"arguments": vars(args), "commands": []})

        def message(line, **kwargs):
            if line.startswith("Waiting for the active"):
                waiting.set()

        active = ["--dataset", "breakfast", "--splits", "1", "--seeds", "0", "1", "2", "3", "4",
                  "--phase", "main", "--device", "cpu", "--runs-dir", "runs/replication",
                  "--output", "results/replication"]
        with patch.object(run, "run_experiments", side_effect=experiment), \
             patch.object(run, "print", side_effect=message, create=True), ThreadPoolExecutor(2) as pool:
            first = pool.submit(run.main, active)
            try:
                self.assertTrue(running.wait(5))
                follower = pool.submit(cross_split.main)
                self.assertTrue(waiting.wait(5))
                cross_split.main()  # A second queue must leave the existing waiter in place.
                self.assertEqual(len(calls), 1)
            finally:
                finish.set()
            first.result(timeout=5)
            follower.result(timeout=5)
            cross_split.main()  # All five completion records can be reused after a restart.
        seeds = list(range(5))
        self.assertEqual(calls, [
            ("breakfast", [1], "main", seeds, "results/replication"),
            ("breakfast", [2, 3, 4], "tuning", [0], "results/cross-split"),
            ("breakfast", [2, 3, 4], "main", seeds, "results/cross-split"),
            ("50salads", [2, 3, 4, 5], "tuning", [0], "results/cross-split"),
            ("50salads", [2, 3, 4, 5], "main", seeds, "results/cross-split"),
        ])

    def test_failed_or_different_run_does_not_release_next_stage(self):
        path = Path("results/replication/plans/breakfast-main.json")
        write_json(path, {"arguments": {"splits": [1], "seeds": [0]}, "commands": []})
        with patch.object(run, "run_experiments", side_effect=RuntimeError("failed")) as start:
            with self.assertRaisesRegex(RuntimeError, "failed"):
                cross_split.main()
        start.assert_called_once()
        self.assertEqual(start.call_args.args[0].seeds, list(range(5)))
        self.assertFalse(Path("results/cross-split/plans").exists())
