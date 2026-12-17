"""Evaluate frozen anticipators on multi-stage and single-stage labels for the same prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.compare import counts_by_video, paired_bootstrap
from anticipation.artifacts import file_digest, ground_truth_digest, require_matching, source_digest, write_json
from anticipation.data import Dataset, read_bundle
from anticipation.evaluate import evaluate, load_run
from anticipation.protocol import ALPHAS, observed_frames
from anticipation.sources import parse_named_source, parse_source
from segmentation.folds import SUBJECT_OF


def segmenter_info(directory, dataset, train, test):
    marker = json.loads((directory / ".done").read_text())
    if not isinstance(marker, dict) or not isinstance(marker.get("jobs"), list):
        raise ValueError(f"{directory}: missing prefix export provenance")
    mapping = file_digest(dataset.root / "mapping.txt")
    require_matching(marker, {"mode": "prefix", "data_root": str(dataset.root.resolve()),
                              "mapping_sha256": mapping}, directory)
    if len(marker["jobs"]) != 1:
        raise ValueError(f"{directory}: expected one full-training-split segmenter")
    job = marker["jobs"][0]
    model = Path(job["model"])
    require_matching(job, {"bundle_sha256": file_digest(test), "model_sha256": file_digest(model / "model.pt")},
                     directory)
    config = json.loads((model / "config.json").read_text())
    if (Path(config["data_root"]) / config["dataset"]).resolve() != dataset.root.resolve():
        raise ValueError(f"{model}: different training dataset")
    training_digest = file_digest(train)
    if file_digest(config["bundle"]) != training_digest:
        raise ValueError(f"{model}: different training bundle")
    trained_on = {"bundle_sha256": training_digest, "mapping_sha256": mapping,
                  "ground_truth_sha256": ground_truth_digest(dataset, read_bundle(train))}
    require_matching(config, {k: v for k, v in trained_on.items() if k in config}, model)
    videos = read_bundle(test)
    source = parse_source(f"prefix:{directory}", dataset)
    accuracy = {}
    for alpha in ALPHAS:
        correct = total = 0
        for video in videos:
            gt = dataset.ground_truth(video)
            t = observed_frames(len(gt), alpha)
            correct += int(np.count_nonzero(source.observe(video, t, len(gt)) == gt[:t]))
            total += t
        accuracy[str(alpha)] = 100 * correct / total
    return {"directory": str(directory), "model_sha256": job["model_sha256"],
            "labels_sha256": source_digest(f"prefix:{directory}", videos), "prefix_frame_accuracy_pct": accuracy,
            **{key: config[key] for key in ("stages", "epochs", "seed", "lr", "sample_rate")}}


def assess(run_dir, alternate, device, repeats):
    config, model = load_run(run_dir, device)
    dataset = Dataset(Path(config["data_root"]) / config["dataset"])
    train = Path(config.get("train_bundle") or dataset.bundle(config["split"], "train"))
    test = Path(config.get("test_bundle") or dataset.bundle(config["split"], "test"))
    training, videos = read_bundle(train), read_bundle(test)
    subject = SUBJECT_OF[config["dataset"]]
    units = [subject(v) for v in videos]
    if set(units).intersection(map(subject, training)):
        raise ValueError("stress evaluation overlaps segmenter training subjects")
    fingerprints = {"train_bundle_sha256": file_digest(train), "test_bundle_sha256": file_digest(test),
                    "mapping_sha256": file_digest(dataset.root / "mapping.txt"),
                    "ground_truth_sha256": ground_truth_digest(dataset, training + videos)}
    require_matching(config, {k: v for k, v in fingerprints.items() if k in config}, run_dir)
    if "classes" in config:
        require_matching(config, {"classes": dataset.classes}, run_dir)
    sidecar = run_dir / "predictions" / f"mstcn__{test.stem}.json"
    saved = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    sources = dict(parse_named_source(s) for s in (config.get("eval_source") or []))
    spec = sources.get("mstcn") or saved.get("source")
    if not spec:
        raise ValueError(f"{run_dir}: missing the reference MS-TCN observation source")
    wrapper, token, directory = spec.partition("prefix:")
    if not token or (wrapper and not wrapper.startswith("smooth:")):
        raise ValueError(f"{run_dir}: expected predicted prefix observations, got {spec}")
    regular = segmenter_info(Path(directory), dataset, train, test)
    if saved:
        require_matching(saved, {"source": spec, "source_sha256": regular["labels_sha256"],
                         "model_sha256": file_digest(run_dir / "model.pt"), "bundle_sha256": file_digest(test)}, sidecar)
        recorded = {"classes": dataset.classes, "ground_truth_sha256": ground_truth_digest(dataset, videos)}
        require_matching(saved, {k: v for k, v in recorded.items() if k in saved}, sidecar)
    single = segmenter_info(alternate, dataset, train, test)
    if regular["stages"] <= 1 or single["stages"] != 1:
        raise ValueError("stress evaluation requires a multi-stage reference and a single-stage alternative")
    require_matching(single, {k: regular[k] for k in ("epochs", "lr", "seed", "sample_rate")}, alternate)
    scores, counts = [], []
    alternate_spec = f"{wrapper}prefix:{alternate}"
    for source in (spec, alternate_spec):
        windows, futures = evaluate(model, dataset, videos, parse_source(source, dataset), config["len_scale"], device)
        scores.append(windows)
        counts.append(counts_by_video(dataset, videos, futures, source)[None])
    delta, draws = paired_bootstrap(counts[0], counts[1], units, repeats=repeats, seed=0)
    windows = [{"alpha": a, "beta": b, "regular_moc": score, "single_stage_moc": scores[1][a, b]}
               for (a, b), score in scores[0].items()]
    return {"dataset": config["dataset"], "split": config["split"], "phase": config.get("phase", "main"),
            "method": config["method"], "seed": config["seed"], "run_dir": str(run_dir),
            "model_sha256": file_digest(run_dir / "model.pt"), "bundle": str(test), **fingerprints,
            "regular_source": spec, "single_stage_source": alternate_spec,
            "videos": len(videos), "subjects": len(set(units)), "regular_segmenter": regular,
            "single_stage_segmenter": single, "regular_moc": float(np.mean(list(scores[0].values()))),
            "single_stage_moc": float(np.mean(list(scores[1].values()))), "difference_points": delta,
            "paired_ci95": np.quantile(draws, [.025, .975]).tolist(), "windows": windows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--single-stage-prefix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("bootstrap repeats must be positive")
    rows = [assess(path, args.single_stage_prefix, args.device, args.repeats) for path in args.run_dir]
    write_json(args.out, {"comparison": "single-stage minus regular prefix observations on each frozen model",
                          "bootstrap_unit": "subject", "bootstrap_repeats": args.repeats, "bootstrap_seed": 0,
                          "runs": rows})
    for row in rows:
        print(f"{row['method']} ({row['phase']}): {row['regular_moc']:.2f}% to "
              f"{row['single_stage_moc']:.2f}% ({row['difference_points']:+.2f} points)")


if __name__ == "__main__":
    main()
