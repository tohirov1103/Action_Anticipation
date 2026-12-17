"""Continue the five-seed replication after the official Breakfast split 1 run finishes.

From the project root, run python -m experiments.cross_split. The first stage attaches to
the existing run, or resumes it from disk if it was interrupted. Later stages tune on seed
0 and apply the selected settings to all five test seeds on the remaining official splits.
"""

import fcntl
import shlex
from datetime import datetime
from pathlib import Path

from experiments import run


def stages():
    seeds = ["0", "1", "2", "3", "4"]
    remaining = [("breakfast", ["2", "3", "4"]), ("50salads", ["2", "3", "4", "5"])]
    yield "breakfast", ["1"], "main", seeds, "results/replication"
    for dataset, splits in remaining:
        yield dataset, splits, "tuning", ["0"], "results/cross-split"
        yield dataset, splits, "main", seeds, "results/cross-split"


def main(*, wait=False, device="cpu"):
    output = Path("results/cross-split")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                print("The cross-split queue is already active.", flush=True)
                return
            print("Waiting for the active cross-split queue to finish.", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        for dataset, splits, phase, seeds, destination in stages():
            options = ["--dataset", dataset, "--splits", *splits, "--seeds", *seeds,
                       "--phase", phase, "--device", device, "--runs-dir", "runs/replication",
                       "--output", destination]
            print(f"{datetime.now().astimezone().isoformat(timespec='seconds')}  "
                  f"python -m experiments.run {shlex.join(options)}", flush=True)
            run.main(options, queued=True)
        print("Completed the remaining Breakfast and 50Salads splits.", flush=True)


if __name__ == "__main__":
    main()
