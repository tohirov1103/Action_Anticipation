"""Evaluate a trained run on the test split with one or more observation sources.

    python -m anticipation.evaluate --run-dir runs/breakfast/split1/B0/seed0 \
        --eval-source gt --eval-source mstcn=prefix:labels/breakfast/mstcn/split1
"""

import argparse
import csv
import io
import json
import fcntl
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from .data import Dataset, read_bundle
from .artifacts import atomic_text, file_digest, write_json, source_digest, ground_truth_digest, require_matching
from .inference import anticipate
from .model import AnticipationRNN
from .protocol import ALPHAS, BETAS, class_counts, evaluation_window, mean_over_classes, observed_frames, predicted_frames
from .sources import parse_named_source, parse_source

RESULT_FIELDS = ["dataset", "split", "method", "obs_source", "eval_set", "seed", "alpha", "beta", "moc"]


def evaluate(model, dataset, videos, source, len_scale, device):
    """MoC per (alpha, beta), and the predicted future frames keyed "<video>/obs<alpha>-pred<beta>"."""
    counts = {(a, b): [0, 0] for a in ALPHAS for b in BETAS}
    predictions = {}
    for video in videos:
        frames = dataset.ground_truth(video)
        n_frames = len(frames)
        for alpha in ALPHAS:
            observed = source.observe(video, observed_frames(n_frames, alpha), n_frames)
            # The recursive decoder only extends its sequence. Shorter horizons share this prefix.
            forecast = anticipate(model, observed, n_frames, max(BETAS), len_scale, device)
            for beta in BETAS:
                future = forecast[:predicted_frames(n_frames, beta)]
                start, end = evaluation_window(n_frames, alpha, beta)
                correct, total = class_counts(frames[start:end], future[:end - start], dataset.n_classes)
                counts[alpha, beta][0] += correct
                counts[alpha, beta][1] += total
                predictions[f"{video}/obs{alpha}-pred{beta}"] = future.astype(np.int16)
    return {key: mean_over_classes(*c) for key, c in counts.items()}, predictions


def append_results(path, rows):
    """Upsert by experiment key, serialising writers and atomically replacing the CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    key = lambda row: tuple(str(row[field]) for field in RESULT_FIELDS if field != "moc")
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = []
        if path.exists() and path.stat().st_size:
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != RESULT_FIELDS:
                    raise ValueError(f"{path}: unexpected CSV schema {reader.fieldnames}")
                existing = list(reader)
        merged = {key(row): row for row in existing}
        merged.update({key(row): row for row in rows})
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(merged.values())
        atomic_text(path, output.getvalue())


def run_evaluation(run_dir, config, model, eval_sources, results_path, device, test_bundle=None, *, reuse=False):
    dataset = Dataset(Path(config["data_root"]) / config["dataset"])
    saved_bundle = test_bundle or config.get("test_bundle")
    bundle = Path(saved_bundle) if saved_bundle else dataset.bundle(config["split"], "test")
    videos = read_bundle(bundle)
    for name, spec in map(parse_named_source, eval_sources):
        prediction_dir = run_dir / "predictions"
        prediction_dir.mkdir(exist_ok=True)
        prediction_path = prediction_dir / f"{name}__{bundle.stem}.npz"
        metadata = {
            "source": spec, "bundle": str(bundle.resolve()), "bundle_sha256": file_digest(bundle),
            "classes": dataset.classes, "model_sha256": file_digest(run_dir / "model.pt"),
            "source_sha256": source_digest(spec, videos),
            "ground_truth_sha256": ground_truth_digest(dataset, videos),
        }
        sidecar = prediction_path.with_suffix(".json")
        reused = reuse and prediction_path.is_file() and sidecar.is_file()
        if reused:
            from analysis.compare import counts_by_video
            require_matching(json.loads(sidecar.read_text()), metadata, prediction_path)
            with np.load(prediction_path, allow_pickle=False) as forecasts:
                totals = counts_by_video(dataset, videos, forecasts, prediction_path).sum(axis=0)
            scores = {window: mean_over_classes(*counts) for window, counts in
                      zip(((a, b) for a in ALPHAS for b in BETAS), totals)}
        else:
            scores, predictions = evaluate(model, dataset, videos, parse_source(spec, dataset), config["len_scale"], device)
            with tempfile.TemporaryDirectory(dir=prediction_dir) as tmp:
                pending = Path(tmp) / prediction_path.name
                np.savez_compressed(pending, **predictions)
                os.replace(pending, prediction_path)
            write_json(sidecar, metadata)
        rows = [
            dict(dataset=config["dataset"], split=config["split"], method=config["method"], obs_source=name,
                 eval_set=bundle.stem, seed=config["seed"], alpha=alpha, beta=beta, moc=round(moc, 4))
            for (alpha, beta), moc in scores.items()
        ]
        if reused and Path(results_path).is_file():
            key_fields = RESULT_FIELDS[:-1]
            pending = {tuple(str(r[k]) for k in key_fields): r for r in rows}
            with Path(results_path).open(newline="") as stream:
                for saved in csv.DictReader(stream):
                    key = tuple(saved[k] for k in key_fields)
                    if key in pending and float(saved["moc"]) != pending.pop(key)["moc"]:
                        raise ValueError(f"{prediction_path}: saved forecasts disagree with the score in {results_path}")
            rows = list(pending.values())
        if rows:
            append_results(results_path, rows)
        if reused:
            print(f"Verified and reused {prediction_path}.", flush=True)
        print(f"\nMoC (%)  observations={name}  videos={len(videos)} ({bundle.stem})")
        print("        " + "".join(f"{f'β={beta}':>9}" for beta in BETAS))
        for alpha in ALPHAS:
            print(f"α={alpha:<5} " + "".join(f"  {scores[alpha, beta]:7.2f}" for beta in BETAS))


def load_run(run_dir, device):
    config = json.loads((Path(run_dir) / "config.json").read_text())
    dataset = Dataset(Path(config["data_root"]) / config["dataset"])
    if config.get("mapping_sha256") and config["mapping_sha256"] != file_digest(dataset.root / "mapping.txt"):
        raise ValueError(f"{run_dir}: class mapping changed since training")
    n_classes = dataset.n_classes
    model = AnticipationRNN(n_classes, config["hidden"], config["layers"], config["max_seq_len"])
    model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location=device, weights_only=True))
    return config, model.to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--eval-source", action="append",
                        help="gt or NAME=SPEC (SPEC: full:DIR or prefix:DIR); repeatable, default gt")
    parser.add_argument("--test-bundle", help="evaluate on this bundle instead of the official test split")
    parser.add_argument("--results", help="default: the results file saved in the run config")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    config, model = load_run(args.run_dir, args.device)
    run_evaluation(Path(args.run_dir), config, model, args.eval_source or config.get("eval_source") or ["gt"],
                   args.results or config.get("results", "results/results.csv"), args.device,
                   args.test_bundle)


if __name__ == "__main__":
    main()
