"""All segmenter training and label exports for one split; rerun to resume after an interruption.

    python -m segmentation.run_split --dataset 50salads --split 1

Needs folds/<dataset>/split<k>/ from `segmentation.folds`. Trains MS-TCNs under
models/mstcn/<dataset>/split<k>/{full, fold0..} and writes under labels/<dataset>/:

    mstcn/split<k>           test videos, prefix mode, full-split model   test-time observations (prefix:)
    mstcn_whole/split<k>     test videos, full mode, full-split model     segmentation metrics only, never an
                                                                          anticipator input (sees future frames)
    in_sample/split<k>       training videos, full-split model, full mode in-sample ablation (full:)
    oof/split<k>             each fold by the model trained without it    proposed training source (full:)
    tune/split<k>            tuning fold, its fold model, prefix mode     tuning observations (prefix:)
    oof_cuts/split<k>        as oof, cuts mode                            proposed training source (cuts:)
    in_sample_cuts/split<k>  as in_sample, cuts mode                      in-sample ablation (cuts:)

The full-split model and its exports come first, so the GT-vs-predicted gap can be measured
(--full-only) before the fold models are trained.
"""

import argparse
import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from anticipation.data import Dataset, read_bundle
from anticipation.artifacts import file_digest, require_matching, write_json, ground_truth_digest
from . import train as train_cli
from .predict import load_model, predict, score
from .train import SAMPLE_RATE


@contextmanager
def model_lock(out):
    """Coordinate ahead-of-queue training and imports with the ordinary split runner."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / f".{out.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--folds", default="folds")
    parser.add_argument("--models", default="models/mstcn")
    parser.add_argument("--labels", default="labels")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--n-iterations", type=int, default=10, help="must match anticipator training")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--full-only", action="store_true", help="stop after the full-split model and its exports")
    subset.add_argument("--models-only", action="store_true", help="pretrain the full and fold models for the queue")
    subset.add_argument("--in-sample-only", action="store_true",
                        help="prepare just the official training observations for the in-sample control")
    parser.add_argument("--regime", choices=["cuts", "full"],
                        help="export only the observations required by this experiment phase; default exports all layouts")
    parser.add_argument("--device")
    parser.add_argument("--phase", choices=["main", "tuning"], default="main")
    parser.add_argument("--seed", type=int, default=1538574472)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save-epochs", type=int, nargs="*", default=[])
    args = parser.parse_args(argv)
    if args.in_sample_only and (args.phase != "main" or args.regime is None):
        parser.error("--in-sample-only requires the main phase and an explicit --regime (cuts or full)")
    if args.device and args.device.split(":")[0] == "cuda":
        if not torch.cuda.is_available():
            parser.exit(1, "PyTorch cannot access CUDA in this process. Run from a GPU-enabled terminal or notebook.\n")
        print(f"Training device: {torch.cuda.get_device_name(torch.device(args.device))}", flush=True)

    dataset = Dataset(Path(args.data_root) / args.dataset)
    split = f"split{args.split}"
    folds_dir = Path(args.folds) / args.dataset / split
    if args.phase == "tuning":
        folds_dir = folds_dir / "tuning"
    if not (args.in_sample_only or args.full_only):
        folds = json.loads((folds_dir / "folds.json").read_text())
    models = Path(args.models) / args.dataset / split
    train_bundle, test_bundle = dataset.bundle(args.split, "train"), dataset.bundle(args.split, "test")
    if args.phase == "tuning":
        models = models / "tuning"
        train_bundle, test_bundle = folds_dir / "train.bundle", folds_dir / "test.bundle"
    videos = read_bundle(train_bundle)
    if not (args.in_sample_only or args.models_only):
        videos += read_bundle(test_bundle)
    missing = [v for v in videos if not (dataset.root / "features" / f"{v}.npy").exists()]
    if missing:
        raise ValueError(f"{args.dataset}: {len(missing)} required feature files missing; first: {missing[:3]}")
    device_args = ["--device", args.device] if args.device else []
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def train(name, bundle):
        out = models / name
        with model_lock(out):
            train_locked(out, bundle)

    def train_locked(out, bundle):
        if (out / "model.pt").exists():
            saved = json.loads((out / "config.json").read_text())
            require_matching(saved, {"dataset": args.dataset, "stages": args.stages, "epochs": args.epochs,
                                    "seed": args.seed, "lr": args.lr,
                                    "sample_rate": SAMPLE_RATE.get(args.dataset, 1)}, str(out))
            if Path(saved["data_root"]).resolve() != Path(args.data_root).resolve() or Path(saved["bundle"]).resolve() != bundle.resolve():
                raise ValueError(f"{out}: dataset or bundle path changed")
            if "bundle_sha256" in saved:
                require_matching(saved, {"bundle_sha256": file_digest(bundle),
                                        "mapping_sha256": file_digest(dataset.root / "mapping.txt")}, str(out))
            if "ground_truth_sha256" in saved:
                require_matching(saved, {"ground_truth_sha256": ground_truth_digest(dataset, read_bundle(bundle))}, str(out))
            missing_epochs = [epoch for epoch in args.save_epochs if not (out / f"epoch-{epoch}.pt").exists()]
            if missing_epochs:
                raise ValueError(f"{out}: requested earlier checkpoints {missing_epochs} were not saved; use a separate model directory")
            print(f"skip training {out}: done", flush=True)
            return
        start = time.time()
        train_cli.main(["--data-root", args.data_root, "--dataset", args.dataset, "--bundle", str(bundle),
                        "--out", str(out), "--epochs", str(args.epochs), "--stages", str(args.stages),
                        "--seed", str(args.seed), "--lr", str(args.lr), "--save-epochs",
                        *map(str, args.save_epochs)] + device_args)
        print(f"trained {out} in {time.time() - start:.0f}s", flush=True)

    def export(name, jobs, mode):
        out = Path(args.labels) / args.dataset / name / split
        if args.phase == "tuning":
            out = out / "tuning"
        signature = {"mode": mode, "n_iterations": args.n_iterations if mode == "cuts" else None,
                     "mapping_sha256": file_digest(dataset.root / "mapping.txt"),
                     "data_root": str(dataset.root.resolve()), "jobs": [
                         {"model": str((models / m).resolve()), "model_sha256": file_digest(models / m / "model.pt"),
                          "bundle": str(b.resolve()), "bundle_sha256": file_digest(b)} for m, b in jobs]}
        if mode == "cuts":
            signature["ground_truth_sha256"] = ground_truth_digest(
                dataset, [v for _, bundle in jobs for v in read_bundle(bundle)])
        if (out / ".done").exists():
            try:
                saved = json.loads((out / ".done").read_text())
            except json.JSONDecodeError:
                saved = None  # Old markers contained only elapsed seconds; regenerate these exports.
            # Older cut exports have no record of the GT boundaries that determined their cuts.
            if isinstance(saved, dict) and (mode != "cuts" or "ground_truth_sha256" in saved):
                require_matching(saved, signature, str(out))
                expected = [out / f"{v}.{'npz' if mode == 'cuts' else 'txt'}"
                            for _, b in jobs for v in read_bundle(b)] if mode != "prefix" else [
                                out / f"obs{a}" / f"{v}.txt" for _, b in jobs for v in read_bundle(b)
                                for a in (0.2, 0.3)]
                if all(p.exists() for p in expected):
                    print(f"skip export {out}: done", flush=True)
                    return
        start, videos = time.time(), []
        # Cuts can take hours. Only reuse videos recorded after a successful atomic export.
        progress = out / ".progress.json"
        completed = set()
        if mode == "cuts" and progress.exists():
            previous = json.loads(progress.read_text())
            require_matching(previous["inputs"], signature, str(progress))
            completed.update(v for v in previous["videos"] if (out / f"{v}.npz").is_file())
        for model_name, bundle in jobs:
            members = read_bundle(bundle)
            videos.extend(members)
            pending = [v for v in members if v not in completed]
            if not pending:
                continue
            model = load_model(models / model_name, dataset.n_classes, device)
            rate = SAMPLE_RATE.get(args.dataset, 1)
            if mode == "cuts":
                for video in pending:
                    predict(model, dataset, [video], mode, out, rate, device, args.n_iterations)
                    completed.add(video)
                    write_json(progress, {"inputs": signature, "videos": sorted(completed)})
                    print(f"{name}: saved prefixes for {video} ({len(completed)} videos ready)", flush=True)
            else:
                predict(model, dataset, pending, mode, out, rate, device, args.n_iterations)
        summary = ""
        if mode == "full":
            m = score(dataset, videos, out, mode)
            summary = f"  Acc {m['acc']:.1f}  Edit {m['edit']:.1f}  F1@10/25/50 {m['f1@10']:.1f}/{m['f1@25']:.1f}/{m['f1@50']:.1f}"
        elif mode == "prefix":
            m = score(dataset, videos, out, mode)
            summary = "  " + "  ".join(f"{k}: Acc {v['acc']:.1f} Edit {v['edit']:.1f}" for k, v in m.items())
        write_json(out / ".done", signature)
        if mode == "cuts":
            progress.unlink(missing_ok=True)
        print(f"exported {out} ({mode}, {len(videos)} videos) in {time.time() - start:.0f}s{summary}", flush=True)

    train("full", train_bundle)
    if args.models_only:
        for j in range(folds["k"]):
            train(f"fold{j}", folds_dir / f"train_without_fold{j}.bundle")
        return
    if args.in_sample_only:
        export("in_sample_cuts" if args.regime == "cuts" else "in_sample", [("full", train_bundle)], args.regime)
        return
    export("mstcn", [("full", test_bundle)], "prefix")
    if args.regime is None:
        export("mstcn_whole", [("full", test_bundle)], "full")
    if args.regime is None or (args.phase == "main" and args.regime == "full"):
        export("in_sample", [("full", train_bundle)], "full")
    if args.full_only:
        return

    fold_jobs = [(f"fold{j}", folds_dir / f"fold{j}.bundle") for j in range(folds["k"])]
    for j in range(folds["k"]):
        train(f"fold{j}", folds_dir / f"train_without_fold{j}.bundle")
    if args.regime in (None, "full"):
        export("oof", fold_jobs, "full")
    if args.regime is None and folds["tune_fold"] is not None:
        export("tune", [fold_jobs[folds["tune_fold"]]], "prefix")
    if args.regime in (None, "cuts"):
        export("oof_cuts", fold_jobs, "cuts")
    if args.regime is None or (args.phase == "main" and args.regime == "cuts"):
        export("in_sample_cuts", [("full", train_bundle)], "cuts")


if __name__ == "__main__":
    main()
