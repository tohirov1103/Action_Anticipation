import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from anticipation import evaluate
from anticipation.artifacts import file_digest, write_json
from anticipation.protocol import ALPHAS, BETAS
from experiments import cross_split, handoff, research, run


class DeviceHandoffTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)

    def test_completed_cpu_receipts_and_all_cuda_stages(self):
        options = ["--dataset", "50salads", "--splits", "1", "--phase", "main", "--device"]
        def complete(args):
            write_json(run.completion_plan(args), {"arguments": vars(args), "commands": []})
        with patch.object(run, "run_experiments", side_effect=complete) as start:
            run.main(options + ["cpu"], queued=True)
            run.main(options + ["cuda"], queued=True)
            self.assertEqual(start.call_count, 1)
            run.main(options + ["cuda", "--seeds", "0"], queued=True)
            self.assertEqual(start.call_count, 2)
        with patch.object(run, "main") as submit:
            cross_split.main(device="cuda")
            self.assertEqual(submit.call_count, 5)
            for call in submit.call_args_list:
                args = call.args[0]
                self.assertEqual(args[args.index("--device") + 1], "cuda")
        with patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(handoff, "take_over") as takeover, self.assertRaises(SystemExit):
            research.cli(["--device", "cuda", "--take-over"])
        takeover.assert_not_called()

    def test_forecasts_and_complete_scores_survive_device_change(self):
        d = Path("data/breakfast")
        (d / "splits").mkdir(parents=True)
        (d / "groundTruth").mkdir()
        (d / "mapping.txt").write_text("0 a\n1 b\n")
        (d / "splits/test.split2.bundle").write_text("P01_test.txt\n")
        (d / "groundTruth/P01_test.txt").write_text("a\n" * 100)
        directory = Path("model")
        directory.mkdir()
        (directory / "model.pt").write_bytes(b"test weights")
        config = {"data_root": "data", "dataset": "breakfast", "split": 2, "len_scale": 6,
                  "method": "B0", "seed": 1}
        preds = {f"P01_test/obs{a}-pred{b}": np.zeros(int(100*b), dtype=np.int16) for a in ALPHAS for b in BETAS}
        results = Path("scores.csv")
        with patch.object(evaluate, "evaluate", return_value=({(a,b):100. for a in ALPHAS for b in BETAS}, preds)):
            evaluate.run_evaluation(directory, config, None, ["gt"], results, "cpu")
        archive = directory / "predictions/gt__test.split2.npz"
        first = (file_digest(archive), results.read_bytes(), results.stat().st_mtime_ns)
        with patch.object(evaluate, "evaluate", side_effect=AssertionError("re-ran a completed forecast")):
            evaluate.run_evaluation(directory, config, None, ["gt"], results, "cuda", reuse=True)
            self.assertEqual(first, (file_digest(archive), results.read_bytes(), results.stat().st_mtime_ns))
            results.unlink()
            evaluate.run_evaluation(directory, config, None, ["gt"], results, "cuda", reuse=True)
            self.assertEqual(results.read_bytes(), first[1])
            results.write_text(results.read_text().replace("100.0", "99.0"))
            with self.assertRaisesRegex(ValueError, "disagree"):
                evaluate.run_evaluation(directory, config, None, ["gt"], results, "cuda", reuse=True)

    @unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open"), "Linux queue handoff")
    def test_live_checkpoint_transfer_with_waiting_supervisor(self):
        for pkg in ("experiments", "segmentation"):
            Path(pkg).mkdir()
            Path(pkg, "__init__.py").touch()
        for root in ("results/final", "results/cross-split", "models/mstcn/breakfast/split2/fold1"):
            Path(root).mkdir(parents=True)
        checkpoint = Path("models/mstcn/breakfast/split2/fold1/checkpoint.pt")
        torch.save({"log": [[1], [2]]}, checkpoint)
        Path("segmentation/run_split.py").write_text(
            "import fcntl, time\nfrom pathlib import Path\n"
            "with open('models/mstcn/breakfast/split2/.fold1.lock', 'a') as lock:\n"
            "    fcntl.flock(lock, fcntl.LOCK_EX)\n    Path('training').touch()\n    time.sleep(20)\n")
        Path("experiments/cross_split.py").write_text(
            "import fcntl, subprocess, sys\n"
            "with open('results/cross-split/.queue.lock','a') as q, open('models/mstcn/breakfast/.experiment.lock','a') as d:\n"
            "    for f in (q,d): fcntl.flock(f,fcntl.LOCK_EX)\n"
            "    sys.exit(subprocess.call([sys.executable,'-m','segmentation.run_split','--dataset','breakfast',"
            "'--phase','main','--device','cpu','--split','2']))\n")
        Path("experiments/research.py").write_text(
            "import fcntl\nfrom pathlib import Path\n"
            "with open('results/final/.queue.lock','a') as f, open('results/cross-split/.queue.lock','a') as c:\n"
            "    fcntl.flock(f,fcntl.LOCK_EX)\n    Path('waiting').touch()\n    fcntl.flock(c,fcntl.LOCK_EX)\n"
            "    Path('duplicate').touch()\n")
        def launch(module, ready):
            p = subprocess.Popen([sys.executable, "-m", module])
            self.addCleanup(p.wait, 5)
            self.addCleanup(p.kill)
            deadline = time.monotonic() + 5
            while not Path(ready).exists():
                if p.poll() is not None or time.monotonic() > deadline:
                    self.fail(f"{module} did not reach {ready}")
                time.sleep(.02)
            return p
        controller = launch("experiments.cross_split", "training")
        waiter = launch("experiments.research", "waiting")
        self.assertEqual(handoff.owner(handoff.CROSS_LOCK, handoff.locks()), controller.pid)
        self.assertTrue(handoff.interrupt_training(controller.pid, waiter.pid, "breakfast", handoff.locks()))
        self.assertNotEqual(controller.wait(5), 0)
        self.assertNotEqual(waiter.wait(5), 0)
        self.assertFalse(Path("duplicate").exists())
        receipt = json.loads(next(Path("results/final/handoffs").glob("*.json")).read_text())
        self.assertEqual(receipt["completed_epochs"], 2)
        self.assertEqual(receipt["checkpoint_sha256"], file_digest(checkpoint))
