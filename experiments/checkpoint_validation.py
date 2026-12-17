"""Score a completed segmentation epoch on the isolated tuning holdout during training."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from anticipation.artifacts import (
    atomic_torch_save, file_digest, ground_truth_digest, require_matching, source_digest, write_json,
)
from anticipation.data import Dataset, read_bundle
from anticipation.protocol import ALPHAS
from segmentation.folds import SUBJECT_OF, check_folds
from segmentation.model import MultiStageModel
from segmentation.predict import predict, score


def validate(dataset, split, fold_dir, model_dir, output, device):
    name = dataset.root.name
    train_bundle, validation_bundle = fold_dir / "train.bundle", fold_dir / "test.bundle"
    training, validation = read_bundle(train_bundle), read_bundle(validation_bundle)
    problems = check_folds(read_bundle(dataset.bundle(split, "train")), read_bundle(dataset.bundle(split, "test")),
                           [training, validation], SUBJECT_OF[name])
    if problems:
        raise ValueError("Invalid tuning holdout: " + ", ".join(problems))
    config = json.loads((model_dir / "config.json").read_text())
    if (Path(config["data_root"]) / config["dataset"]).resolve() != dataset.root.resolve():
        raise ValueError("The segmenter was trained on a different dataset")
    require_matching(config, {"dataset": name, "bundle_sha256": file_digest(train_bundle),
                              "mapping_sha256": file_digest(dataset.root / "mapping.txt"),
                              "ground_truth_sha256": ground_truth_digest(dataset, training)}, model_dir)

    # The trainer publishes each epoch by atomic replacement. Read the epoch and weights
    # together so another epoch can finish during inference without changing this snapshot.
    saved = torch.load(model_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    epoch = len(saved["log"])
    if not 1 <= epoch <= config["epochs"] or saved["log"][-1][0] != epoch:
        raise ValueError("Invalid completed epoch in the training checkpoint")
    if sorted(saved["videos"]) != sorted(training):
        raise ValueError("Checkpoint training videos differ from the tuning training fold")
    model = MultiStageModel(dataset.n_classes, num_stages=config["stages"])
    model.load_state_dict(saved["model"])
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite weights in the training checkpoint")
    model.to(device)

    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"segmenter-epoch-{epoch}"
    if destination.exists():
        raise FileExistsError(f"Epoch {epoch} already has a diagnostic at {destination}")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "diagnostic"
        weights = stage / "model"
        atomic_torch_save(weights / "model.pt", saved["model"])
        write_json(weights / "config.json", config | {"epochs": epoch, "out": str(destination / "model")})
        prefix = stage / "prefix"
        predict(model, dataset, validation, "prefix", prefix, config["sample_rate"], device)
        metrics = score(dataset, validation, prefix, "prefix")
        report = {
            "dataset": name, "split": split, "phase": "tuning", "epoch": epoch,
            "scheduled_epochs": config["epochs"], "training_model_dir": str(model_dir),
            "training_videos": len(training), "validation_videos": len(validation),
            "validation_subjects": len({SUBJECT_OF[name](v) for v in validation}),
            "validation_prefixes": len(validation) * len(ALPHAS),
            "train_bundle_sha256": config["bundle_sha256"],
            "validation_bundle_sha256": file_digest(validation_bundle),
            "validation_ground_truth_sha256": ground_truth_digest(dataset, validation),
            "model_sha256": file_digest(weights / "model.pt"),
            "labels_sha256": source_digest(f"prefix:{prefix}", validation),
            "metrics": metrics,
        }
        write_json(stage / "report.json", report)
        stage.rename(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(SUBJECT_OF))
    parser.add_argument("--split", default=1, type=int)
    parser.add_argument("--data-root", default="data", type=Path)
    parser.add_argument("--folds", default="folds", type=Path)
    parser.add_argument("--models", default="models/mstcn", type=Path)
    parser.add_argument("--output", default="results/diagnostics", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    relative = Path(args.dataset) / f"split{args.split}" / "tuning"
    destination = validate(Dataset(args.data_root / args.dataset), args.split, args.folds / relative,
                           args.models / relative / "full", args.output / relative, args.device)
    print(destination / "report.json")


if __name__ == "__main__":
    main()
