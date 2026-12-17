"""Train the RNN anticipator on one split, then evaluate it on the test split.

    # B0: ground-truth observations
    python -m anticipation.train --dataset breakfast --split 1 --method B0 --seed 0

    # proposed: out-of-fold segmenter labels with probability p
    python -m anticipation.train --dataset breakfast --split 1 --method proposed_p0.5 --seed 0 \
    --train-source cuts:labels/breakfast/oof_cuts/split1 --p 0.5 \
        --eval-source gt --eval-source mstcn=prefix:labels/breakfast/mstcn/split1
"""

import argparse
import csv
import fcntl
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import Dataset, read_bundle
from .artifacts import file_digest, require_matching, write_json, source_digest, atomic_torch_save, ground_truth_digest
from .evaluate import run_evaluation, load_run
from .examples import build_examples
from .model import AnticipationRNN
from .sources import parse_source

# Lengths are fed in units of N / len_scale. The original's default 6 suits Breakfast (~6 segments
# per video); with 50Salads' ~20 segments it shrinks the length targets until the ReLU length
# outputs collapse to zero, so 50Salads uses 20 (chosen on the tuning fold of split 1).
LEN_SCALE = {"50salads": 20.0}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_tensors(inputs, device):
    return tuple(torch.as_tensor(a, device=device) for a in (inputs.labels, inputs.lengths, inputs.seq_len))


def mix_inputs(gt, source, idx, use_source):
    """Inputs of the examples `idx`, taken from `source` where use_source is set and from gt elsewhere."""
    return tuple(torch.where(use_source.view(-1, *[1] * (g.dim() - 1)), s[idx], g[idx]) for g, s in zip(gt, source))


def fit(model, examples, p, epochs, batch_size, lr, seed, device, checkpoint_dir=None):
    """Adam on cross-entropy for the next action plus MSE on the two lengths, as in the original.
    Every epoch, each example uses the source's observed labels with probability p."""
    gt, source = to_tensors(examples.gt, device), to_tensors(examples.source, device)
    target_label = torch.as_tensor(examples.target_label, device=device)
    target_lengths = torch.as_tensor(examples.target_lengths, device=device)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    checkpoint = Path(checkpoint_dir) / "checkpoint.pt" if checkpoint_dir else None
    if checkpoint and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        losses = saved["losses"]
        generator.set_state(saved["generator"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        if torch.cuda.is_available() and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        print(f"resume anticipator after epoch {len(losses)}", flush=True)
    model.train()
    for epoch in range(len(losses), epochs):
        order = torch.randperm(len(examples), generator=generator).to(device)
        use_source = (torch.rand(len(examples), generator=generator) < p).to(device)
        total, n_batches = 0.0, 0
        for start in range(0, len(examples), batch_size):
            idx = order[start:start + batch_size]
            logits, lengths = model(*mix_inputs(gt, source, idx, use_source[idx]))
            loss = F.cross_entropy(logits, target_label[idx]) + F.mse_loss(lengths, target_lengths[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite anticipator loss at epoch {epoch + 1}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            n_batches += 1
        losses.append(total / n_batches)
        print(f"epoch {epoch + 1}/{epochs}  loss {losses[-1]:.4f}", flush=True)
        if checkpoint:
            atomic_torch_save(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "losses": losses,
                        "generator": generator.get_state(), "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []})
    return losses


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True, help="dataset folder under --data-root, e.g. breakfast")
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--method", required=True, help="name of the training variant in the results, e.g. B0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-source", default="gt", help="gt, cuts:DIR, full:DIR or corrupt:PROFILE.json")
    parser.add_argument("--p", type=float, default=1.0, help="probability of using --train-source over gt")
    parser.add_argument("--train-bundle", help="train on this bundle instead of the official train split")
    parser.add_argument("--test-bundle", help="evaluate on this bundle instead of the official test split")
    parser.add_argument("--eval-source", action="append",
                        help="gt or NAME=SPEC (SPEC: full:DIR or prefix:DIR); repeatable, default gt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=25)
    parser.add_argument("--len-scale", type=float,
                        help="lengths are fed in units of N / len_scale; default 20 for 50salads, else 6")
    parser.add_argument("--n-iterations", type=int, default=10, help="training cuts per segment")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    parser.add_argument("--resume", action="store_true", help="reuse a compatible completed model and evaluate it")
    parser.add_argument("--reuse-forecasts", action="store_true", help="verify and reuse saved forecasts when resuming")
    parser.add_argument("--phase", choices=["main", "tuning"], help="custom test bundles default to a separate tuning namespace")
    args = parser.parse_args(argv)
    if args.len_scale is None:
        args.len_scale = LEN_SCALE.get(args.dataset, 6.0)
    if not 0 <= args.p <= 1 or args.lr <= 0 or args.len_scale <= 0:
        parser.error("p must be in [0, 1]; lr and len-scale must be positive")
    if args.seed < 0 or args.split < 1:
        parser.error("seed must be nonnegative and split must be positive")
    if min(args.epochs, args.batch_size, args.hidden, args.layers, args.max_seq_len, args.n_iterations) < 1:
        parser.error("epochs, batch-size, hidden, layers, max-seq-len and n-iterations must be positive")
    if args.resume and args.overwrite:
        parser.error("choose either --resume or --overwrite")
    args.phase = args.phase or ("tuning" if args.test_bundle else "main")
    if args.phase == "tuning" and not args.test_bundle:
        parser.error("tuning requires an explicit --test-bundle from the official training split")
    args.results = args.results or ("results/tuning.csv" if args.phase == "tuning" else "results/results.csv")
    for value in (args.method, args.dataset):
        if Path(value).name != value or value in {".", ".."}:
            parser.error("method and dataset must be simple directory names")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.runs_dir) / args.dataset / f"split{args.split}"
    if args.phase == "tuning":
        root = root / "tuning"
    run_dir = root / args.method / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # A baseline can be prepared while its evaluation segmenter is still training.
    # Recheck model/checkpoint state only after the previous writer finishes.
    with (run_dir / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train_run(args, run_dir)


def train_run(args, run_dir):
    if (run_dir / "model.pt").exists() and not (args.overwrite or args.resume):
        raise SystemExit(f"{run_dir} already holds a trained model; pass --overwrite to replace it")
    seed_everything(args.seed)

    dataset = Dataset(Path(args.data_root) / args.dataset)
    train_bundle = Path(args.train_bundle or dataset.bundle(args.split, "train"))
    test_bundle = Path(args.test_bundle or dataset.bundle(args.split, "test"))
    videos, test_videos = read_bundle(train_bundle), read_bundle(test_bundle)
    if set(videos) & set(test_videos):
        raise ValueError("training and evaluation bundles overlap")
    from segmentation.folds import SUBJECT_OF
    if args.dataset in SUBJECT_OF:
        subject_of = SUBJECT_OF[args.dataset]
        if {subject_of(v) for v in videos} & {subject_of(v) for v in test_videos}:
            raise ValueError("training and evaluation bundles share subjects")
        if args.phase == "tuning" and not set(videos + test_videos) <= set(read_bundle(dataset.bundle(args.split, "train"))):
            raise ValueError("tuning data must be contained entirely in the official training split")
    identity = {key: getattr(args, key) for key in (
        "dataset", "split", "method", "seed", "train_source", "p", "epochs", "batch_size", "lr",
        "hidden", "layers", "max_seq_len", "len_scale", "n_iterations", "train_bundle", "test_bundle")}
    identity.update(train_bundle_sha256=file_digest(train_bundle), test_bundle_sha256=file_digest(test_bundle),
                    mapping_sha256=file_digest(dataset.root / "mapping.txt"),
                    ground_truth_sha256=ground_truth_digest(dataset, videos + test_videos),
                    source_sha256=source_digest(args.train_source, videos))
    if args.resume and (run_dir / "model.pt").exists():
        saved, model = load_run(run_dir, args.device)
        # Legacy runs have no content fingerprints; require all their recorded settings to match.
        require_matching(saved, {k: v for k, v in identity.items() if k in saved}, str(run_dir))
        run_evaluation(run_dir, saved, model, args.eval_source or saved.get("eval_source") or ["gt"],
                       args.results, args.device, args.test_bundle, reuse=args.reuse_forecasts)
        return
    if (run_dir / "config.json").exists() and not args.overwrite:
        saved = json.loads((run_dir / "config.json").read_text())
        require_matching(saved, {k: v for k, v in identity.items() if k in saved}, str(run_dir))
    if args.overwrite:
        (run_dir / "checkpoint.pt").unlink(missing_ok=True)
    source = None if args.train_source == "gt" else parse_source(args.train_source, dataset)
    examples = build_examples(dataset, videos, source, args.len_scale, args.n_iterations, args.max_seq_len)
    print(f"{len(videos)} training videos, {len(examples)} examples, "
          f"{examples.n_source_fallback} source fallbacks to gt")

    config = vars(args) | identity | {"n_classes": dataset.n_classes, "n_examples": len(examples),
                                     "classes": dataset.classes,
                                     "torch_version": torch.__version__, "numpy_version": np.__version__}
    write_json(run_dir / "config.json", config)
    model = AnticipationRNN(dataset.n_classes, args.hidden, args.layers, args.max_seq_len).to(args.device)
    losses = fit(model, examples, args.p, args.epochs, args.batch_size, args.lr, args.seed, args.device, run_dir)
    atomic_torch_save(run_dir / "model.pt", model.state_dict())
    with (run_dir / "log.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("epoch", "loss"), *enumerate(losses, start=1)])

    run_evaluation(run_dir, config, model, args.eval_source or ["gt"], args.results, args.device, args.test_bundle)


if __name__ == "__main__":
    main()
