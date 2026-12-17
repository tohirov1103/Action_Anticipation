"""Label the videos of a bundle with a trained MS-TCN, in the layouts the anticipator reads.

    python -m segmentation.predict --model models/mstcn/breakfast/split1/full --dataset breakfast \
        --bundle data/breakfast/splits/test.split1.bundle --mode prefix --out labels/breakfast/mstcn/split1

Modes (see anticipation/sources.py):
    full     DIR/<video>.txt from the whole video
    prefix   DIR/obs<alpha>/<video>.txt from the first int(alpha * N) frames only (test time)
    cuts     DIR/<video>.npz, one prefix output per training cut, each from its prefix only
full and prefix also write DIR/metrics.json (Acc, Edit, F1 against the ground truth).
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from anticipation.data import Dataset, read_bundle
from anticipation.examples import cut_points
from anticipation.protocol import ALPHAS, observed_frames
from .metrics import segmentation_metrics
from .model import MultiStageModel
from .train import SAMPLE_RATE, load_video


@torch.no_grad()
def segment(model, features, sample_rate, device):
    """Frame-wise class ids for features (2048, n), computed from these frames only."""
    x = torch.tensor(np.asarray(features[:, ::sample_rate]), dtype=torch.float32, device=device)[None]
    predicted = model(x)[-1, 0].argmax(0).cpu().numpy()
    return np.repeat(predicted, sample_rate)[:features.shape[1]]


def write_labels(path, frames, classes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{classes[c]}\n" for c in frames))


def predict(model, dataset, videos, mode, out, sample_rate, device, n_iterations=10):
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    for video in videos:
        features, frames = load_video(dataset, video)
        if mode == "full":
            write_labels(out / f"{video}.txt", segment(model, features, sample_rate, device), dataset.classes)
        elif mode == "prefix":
            for alpha in ALPHAS:
                t = observed_frames(len(frames), alpha)
                write_labels(out / f"obs{alpha}" / f"{video}.txt",
                             segment(model, features[:, :t], sample_rate, device), dataset.classes)
        else:
            # Publish a complete video archive so interruption cannot leave a truncated final file.
            with tempfile.NamedTemporaryFile(dir=out, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, **{
                        str(t): segment(model, features[:, :t], sample_rate, device).astype(np.int16)
                        for t in cut_points(frames, n_iterations)})
                temporary.replace(out / f"{video}.npz")
            finally:
                temporary.unlink(missing_ok=True)


def score(dataset, videos, out, mode):
    """Segmentation metrics of a full or prefix output folder; written to out/metrics.json."""
    if mode == "full":
        metrics = segmentation_metrics(
            [(dataset.read_labels(out / f"{v}.txt"), dataset.ground_truth(v)) for v in videos])
    else:
        metrics = {f"obs{alpha}": segmentation_metrics(
            [(dataset.read_labels(out / f"obs{alpha}" / f"{v}.txt"),
              dataset.ground_truth(v)[:observed_frames(len(dataset.ground_truth(v)), alpha)]) for v in videos])
            for alpha in ALPHAS}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def load_model(model_dir, n_classes, device, weights="model.pt"):
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    model = MultiStageModel(n_classes, num_stages=config["stages"])
    model.load_state_dict(torch.load(model_dir / weights, map_location=device, weights_only=True))
    return model.to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True, help="model folder written by segmentation.train")
    parser.add_argument("--weights", default="model.pt", help="e.g. epoch-30.pt for an earlier checkpoint")
    parser.add_argument("--bundle", required=True, help="videos to label")
    parser.add_argument("--mode", required=True, choices=["full", "prefix", "cuts"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-iterations", type=int, default=10, help="cuts mode: must match anticipator training")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    dataset = Dataset(Path(args.data_root) / args.dataset)
    videos = read_bundle(args.bundle)
    model = load_model(args.model, dataset.n_classes, args.device, args.weights)
    predict(model, dataset, videos, args.mode, Path(args.out), SAMPLE_RATE.get(args.dataset, 1), args.device,
            args.n_iterations)
    if args.mode != "cuts":
        print(json.dumps(score(dataset, videos, Path(args.out), args.mode), indent=2))


if __name__ == "__main__":
    main()
