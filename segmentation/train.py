"""Train one MS-TCN on the videos of a bundle, with the original hyperparameters.

    python -m segmentation.train --dataset 50salads --bundle data/50salads/splits/train.split1.bundle \
        --out models/mstcn/50salads/split1/full
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from anticipation.data import Dataset, read_bundle
from anticipation.artifacts import file_digest, write_json, require_matching, atomic_torch_save, ground_truth_digest
from .model import MultiStageModel, mstcn_loss

# 50Salads features are 30 fps; the original trains on every second frame (15 fps) and repeats
# each prediction to return to 30 fps.
SAMPLE_RATE = {"50salads": 2}


def load_video(dataset, video):
    """Validate frame alignment instead of silently training on truncated data."""
    features = np.load(dataset.root / "features" / f"{video}.npy", mmap_mode="r")
    frames = dataset.ground_truth(video)
    if features.shape != (2048, len(frames)) or not np.issubdtype(features.dtype, np.floating):
        raise ValueError(f"{video}: expected floating features (2048, {len(frames)}), got {features.shape}/{features.dtype}")
    return features, frames


def train(dataset, videos, out, sample_rate, epochs, lr, seed, device, save_epochs=(), stages=4):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    model = MultiStageModel(dataset.n_classes, num_stages=stages).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    videos = list(videos)
    log = []
    checkpoint = out / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        log, videos = saved["log"], saved["videos"]
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if torch.cuda.is_available() and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        print(f"resume segmenter after epoch {len(log)}", flush=True)
    model.train()
    for epoch in range(len(log) + 1, epochs + 1):
        start, total_loss, correct, total = time.time(), 0.0, 0, 0
        random.shuffle(videos)
        for video in videos:
            features, frames = load_video(dataset, video)
            x = torch.tensor(np.asarray(features[:, ::sample_rate]), dtype=torch.float32, device=device)[None]
            target = torch.as_tensor(frames[::sample_rate], device=device)[None]
            outputs = model(x)
            loss = mstcn_loss(outputs, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite segmentation loss at epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (outputs[-1].argmax(1) == target).sum().item()
            total += target.numel()
        log.append((epoch, total_loss / len(videos), correct / total, time.time() - start))
        print(f"epoch {epoch}/{epochs}  loss {log[-1][1]:.4f}  train acc {log[-1][2]:.4f}  {log[-1][3]:.0f}s", flush=True)
        if epoch in save_epochs:
            atomic_torch_save(out / f"epoch-{epoch}.pt", model.state_dict())
        atomic_torch_save(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "log": log,
                    "videos": videos, "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []})
    atomic_torch_save(out / "model.pt", model.state_dict())
    with (out / "log.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("epoch", "loss", "train_acc", "seconds"), *log])
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--bundle", required=True, help="videos to train on")
    parser.add_argument("--out", required=True, help="model folder")
    parser.add_argument("--stages", type=int, default=4, help="1 gives the weaker single-stage TCN")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=1538574472, help="default: the original's seed")
    parser.add_argument("--save-epochs", type=int, nargs="*", default=[],
                        help="also keep these epochs' weights (several error samples per video)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.stages < 1 or args.epochs < 1 or args.lr <= 0:
        parser.error("stages, epochs and lr must be positive")

    out = Path(args.out)
    if (out / "model.pt").exists():
        raise SystemExit(f"{out} already holds a trained model")
    out.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(Path(args.data_root) / args.dataset)
    sample_rate = SAMPLE_RATE.get(args.dataset, 1)
    config = vars(args) | {"sample_rate": sample_rate, "bundle_sha256": file_digest(args.bundle),
                          "mapping_sha256": file_digest(dataset.root / "mapping.txt"),
                          "ground_truth_sha256": ground_truth_digest(dataset, read_bundle(args.bundle))}
    if (out / "config.json").exists():
        saved = json.loads((out / "config.json").read_text())
        require_matching(saved, {k: v for k, v in config.items() if k != "device"}, str(out))
    write_json(out / "config.json", config)
    train(dataset, read_bundle(args.bundle), out, sample_rate, args.epochs, args.lr, args.seed, args.device,
          set(args.save_epochs), args.stages)


if __name__ == "__main__":
    main()
