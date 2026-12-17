"""Transfer this workspace's running Linux CPU study to the foreground GPU launcher."""

import fcntl
import os
import signal
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from anticipation.artifacts import file_digest, write_json


FINAL_LOCK = Path("results/final/.queue.lock")
CROSS_LOCK = Path("results/cross-split/.queue.lock")


def locks():
    owners = {}
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        if fields[1:4] == ["FLOCK", "ADVISORY", "WRITE"]:
            major, minor, inode = fields[5].split(":")
            owners[os.makedev(int(major, 16), int(minor, 16)), int(inode)] = int(fields[4])
    return owners


def owner(path, owners):
    if path.exists():
        st = path.stat()
        return owners.get((st.st_dev, st.st_ino))


def busy(path):
    if not path.exists():
        return False
    with path.open() as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def invocation(pid):
    args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().rstrip("\0").split("\0")
    if "-m" not in args or not Path(args[0]).name.startswith("python"):
        return "", []
    index = args.index("-m") + 1
    return args[index], args[index + 1:]


def children(pid):
    return [int(v) for v in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]


def training_checkpoint(pid, dataset, owners):
    module, args = invocation(pid)
    if module not in ("segmentation.run_split", "anticipation.train"):
        return
    options = dict(zip(args, args[1:]))
    if options.get("--device") != "cpu" or options.get("--dataset") != dataset:
        return
    split = int(options["--split"])
    suffix = Path("tuning") if options["--phase"] == "tuning" else Path()
    if module == "segmentation.run_split":
        root = Path("models/mstcn") / dataset / f"split{split}" / suffix
        candidates = [(root / key, root / f".{key}.lock") for key in ("full", "fold0", "fold1", "fold2", "fold3")]
    else:
        root = Path("runs/replication") / dataset / f"split{split}" / suffix
        run = root / options["--method"] / f"seed{int(options['--seed'])}"
        candidates = [(run, run / ".training.lock")]
    for model, lock in candidates:
        checkpoint = model / "checkpoint.pt"
        if owner(lock, owners) == pid and checkpoint.is_file() and not (model / "model.pt").exists():
            return checkpoint


def interrupt_training(controller, follower, dataset, owners):
    """Only interrupt a controller's own training child with an atomically saved epoch."""
    for pid in children(controller):
        checkpoint = training_checkpoint(pid, dataset, owners)
        if not checkpoint:
            continue
        with ExitStack() as resources:
            worker_fd = os.pidfd_open(pid)
            resources.callback(os.close, worker_fd)
            follower_fd = None
            if follower and follower != controller:
                follower_fd = os.pidfd_open(follower)
                resources.callback(os.close, follower_fd)
            # Pin PIDs and recheck actual file locks, parent and command before signalling.
            current = locks()
            if (owner(CROSS_LOCK, current) != controller or pid not in children(controller)
                    or training_checkpoint(pid, dataset, current) != checkpoint):
                return False
            if follower_fd is not None and (owner(FINAL_LOCK, current) != follower or children(follower)
                    or invocation(follower) not in (("experiments.research", []), ("experiments.research", ["--device", "cpu"]))):
                return False
            # Stop briefly so the child cannot transition into scoring or export while we check.
            signal.pidfd_send_signal(worker_fd, signal.SIGSTOP)
            try:
                for _ in range(100):
                    status = Path(f"/proc/{pid}/status").read_text().splitlines()
                    if any(s.startswith("State:") and s.split()[1] == "T" for s in status):
                        break
                    time.sleep(.02)
                else:
                    return False
                if training_checkpoint(pid, dataset, locks()) != checkpoint:
                    return False
                import torch
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                epochs = len(state["log"] if "log" in state else state["losses"])
                timestamp = datetime.now().astimezone()
                write_json(Path("results/final/handoffs") / f"{timestamp:%Y%m%d-%H%M%S-%f}.json",
                           {"requested_at": timestamp.isoformat(), "from_device": "cpu", "to_device": "cuda",
                            "checkpoint": str(checkpoint), "completed_epochs": epochs,
                            "checkpoint_sha256": file_digest(checkpoint)})
                if follower_fd is not None:
                    signal.pidfd_send_signal(follower_fd, signal.SIGTERM)
                print(f"Transferring CPU training after epoch {epochs} from {checkpoint}.", flush=True)
                signal.pidfd_send_signal(worker_fd, signal.SIGTERM)
            finally:
                try:
                    signal.pidfd_send_signal(worker_fd, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            return True
    return False


def take_over():
    """Completed exports/scoring may finish. Never stop an independent models-only worker."""
    if busy(FINAL_LOCK) or busy(CROSS_LOCK):
        print("Waiting for a saved CPU training checkpoint or a completed queue.", flush=True)
    while busy(FINAL_LOCK) or busy(CROSS_LOCK):
        try:
            owners = locks()
            controller, follower = owner(CROSS_LOCK, owners), owner(FINAL_LOCK, owners)
            for path, pid in ((CROSS_LOCK, controller), (FINAL_LOCK, follower)):
                if busy(path) and not pid:
                    raise RuntimeError(f"Cannot identify the owner of {path}. Run the takeover in the laptop terminal.")
                if pid:
                    module, args = invocation(pid)
                    if module not in ("experiments.cross_split", "experiments.research") or args not in ([], ["--device", "cpu"]):
                        raise RuntimeError(f"{path} is held by another queue. Leaving it running.")
            if controller:
                for dataset in ("breakfast", "50salads"):
                    if owner(Path("models/mstcn") / dataset / ".experiment.lock", owners) == controller:
                        interrupt_training(controller, follower, dataset, owners)
        except (FileNotFoundError, ProcessLookupError):
            pass  # A subprocess finished during inspection. Rediscover it under the live locks.
        time.sleep(2)
