"""Exercise tuning, calibration, all five methods, bootstrap and plots on synthetic features.

This is an integration check, not a research result. It never reads/writes real dataset runs.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .run import main as run
from anticipation.artifacts import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="smoke")
    args = parser.parse_args(argv)
    root = Path(args.out).resolve()
    dataset = root / "data" / "breakfast"
    marker = root / "SYNTHETIC.json"
    if root.exists() and not marker.exists():
        raise ValueError(f"{root}: use a new directory dedicated to synthetic smoke artifacts")
    if not marker.exists():
        root.mkdir(parents=True)
        write_json(marker, {"synthetic": True, "purpose": "integration test, not benchmark evidence", "seed": 17})
        (dataset / "splits").mkdir(parents=True)
        (dataset / "features").mkdir()
        (dataset / "groundTruth").mkdir()
        (dataset / "mapping.txt").write_text("0 idle\n1 prepare\n2 pour\n3 stir\n")
        rng = np.random.default_rng(17)
        centres = rng.normal(size=(4, 2048)).astype(np.float32)
        videos = [f"P{s:02d}_cam01_P{s:02d}_toy" for s in range(3, 11)]
        for video in videos:
            frames = np.repeat([0, 1, 2, 3, 0], rng.integers(14, 25, size=5))
            (dataset / "groundTruth" / f"{video}.txt").write_text("".join(f"{['idle', 'prepare', 'pour', 'stir'][c]}\n" for c in frames))
            features = centres[frames].T + rng.normal(0, .2, (2048, len(frames))).astype(np.float32)
            np.save(dataset / "features" / f"{video}.npy", features)
        for part, subset in (("train", videos[:6]), ("test", videos[6:])):
            (dataset / "splits" / f"{part}.split1.bundle").write_text("".join(f"{v}.txt\n" for v in subset))
    common = ["--dataset", "breakfast", "--splits", "1", "--seeds", "0", "--k", "2",
              "--data-root", str(root / "data"), "--folds", str(root / "folds"),
              "--models", str(root / "models"), "--labels", str(root / "labels"),
              "--runs-dir", str(root / "runs"), "--output", str(root / "results"),
              "--stages", "1", "--seg-epochs", "1", "--epoch-grid", "1", "--p-grid", ".5",
              "--smooth-grid", "3", "--n-iterations", "2", "--hidden", "16", "--layers", "1",
              "--calibration-prefixes", "12", "--calibration-candidates", "8", "--bootstrap-repeats", "100", "--device", "cpu"]
    for phase in ("tuning", "main"):
        run(common + ["--phase", phase])
    from analysis.compare import compare_runs
    comparison = compare_runs(root / "data", root / "runs", "breakfast", "B0", "proposed", "mstcn", [1], [0], 100)
    write_json(root / "results" / "analysis" / "comparison.json", comparison)
    from analysis.failures import export_failures
    export_failures(root / "runs/breakfast/split1/proposed/seed0", "mstcn", root / "results/analysis/failures")
    video = "P09_cam01_P09_toy"
    subprocess.run([sys.executable, "-m", "analysis.timeline", "--data-root", str(root / "data"),
                    "--dataset", "breakfast", "--video", video, "--prediction",
                    f"Proposed={root}/runs/breakfast/split1/proposed/seed0/predictions/mstcn__test.split1.npz",
                    "--out", str(root / "results/analysis/timeline.svg")], check=True)
    print(json.dumps({"synthetic": True, "out": str(root), "status": "complete"}, indent=2))


if __name__ == "__main__":
    main()
