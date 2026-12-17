"""Train timing-only and class-only corruption controls using a fitted B1 run's settings."""

import argparse
import csv
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np

from analysis.compare import counts_by_video, paired_bootstrap, prediction_counts
from anticipation import corruption, train
from anticipation.artifacts import file_digest, ground_truth_digest, require_matching, source_digest, write_json
from anticipation.data import Dataset, read_bundle
from anticipation.evaluate import append_results, evaluate, load_run
from anticipation.protocol import ALPHAS, BETAS
from anticipation.sources import parse_named_source, parse_source
from segmentation.folds import SUBJECT_OF


def run(args, config, out):
    dataset = Dataset(Path(config["data_root"]) / config["dataset"])
    training = Path(config.get("train_bundle") or dataset.bundle(config["split"], "train"))
    evaluation = Path(config.get("test_bundle") or dataset.bundle(config["split"], "test"))
    members, held = read_bundle(training), read_bundle(evaluation)
    identity = {"train_bundle_sha256": file_digest(training), "test_bundle_sha256": file_digest(evaluation),
                "ground_truth_sha256": ground_truth_digest(dataset, members + held),
                "mapping_sha256": file_digest(dataset.root / "mapping.txt")}
    require_matching(config, identity, args.reference_run)
    kind, _, path = config["train_source"].partition(":")
    if kind != "corrupt":
        raise ValueError("the reference run must be trained with the calibrated B1 corruption profile")
    require_matching(config, {"source_sha256": file_digest(path)}, args.reference_run)
    base = json.loads(Path(path).read_text())
    calibration = {"bundle_sha256": identity["train_bundle_sha256"], "mapping_sha256": identity["mapping_sha256"],
                   "fit_videos": sorted(members), "n_iterations": config["n_iterations"],
                   "source_sha256": source_digest(base["source"], members)}
    require_matching(base, {**calibration, "mode": "all"}, path)
    predicted = dict(parse_named_source(s) for s in config["eval_source"])["mstcn"]
    options = base["calibration_options"]
    profiles = {config["method"]: base}
    csv_path = out / "scores.csv"
    prefix_digest = source_digest(predicted, held)
    inputs = {"reference_model_sha256": file_digest(args.reference_run / "model.pt"),
              "reference_profile_sha256": file_digest(path), "evaluation_prefix_sha256": prefix_digest, **identity}
    sidecar = args.reference_run / "predictions" / f"mstcn__{evaluation.stem}.json"
    if sidecar.is_file():
        require_matching(json.loads(sidecar.read_text()), {"source": predicted, "source_sha256": prefix_digest,
                         "model_sha256": inputs["reference_model_sha256"], "bundle_sha256": identity["test_bundle_sha256"]}, sidecar)
    identity_path = out / "inputs.json"
    if identity_path.exists():
        require_matching(json.loads(identity_path.read_text()), inputs, identity_path)
    write_json(identity_path, inputs)

    common = ["--dataset", config["dataset"], "--data-root", config["data_root"], "--split", str(config["split"])]
    counts = {}
    for mode in ("boundary", "class"):
        profile = out / "profiles" / f"{mode}.json"
        if not profile.exists():
            corruption.main(common + ["--mode", mode, "--source", base["source"], "--bundle", str(training),
                "--n-iterations", str(base["n_iterations"]), "--seed", str(base["seed"]),
                "--max-prefixes", str(options["max_prefixes"]), "--candidates", str(options["candidates"]),
                "--out", str(profile)])
        variant = json.loads(profile.read_text())
        require_matching(variant, {**calibration, "source": base["source"], "seed": base["seed"],
                         "calibration_options": options, "schema_version": 2, "mode": mode}, profile)
        method = f"B1_{mode}"
        profiles[method] = variant
        flags = []
        for key in ("seed", "epochs", "p", "batch_size", "lr", "hidden", "layers", "max_seq_len", "len_scale", "n_iterations"):
            flags.extend(["--" + key.replace("_", "-"), str(config[key])])
        for key in ("train_bundle", "test_bundle"):
            if config.get(key):
                flags.extend(["--" + key.replace("_", "-"), config[key]])
        train.main(common + flags + ["--method", method, "--train-source", f"corrupt:{profile}", "--phase", config["phase"],
                   "--eval-source", "gt", "--eval-source", f"mstcn={predicted}", "--runs-dir", str(args.runs_dir),
                   "--results", str(csv_path), "--device", args.device, "--resume"])
        runs = args.runs_dir / config["dataset"] / f"split{config['split']}"
        if config["phase"] == "tuning":
            runs /= "tuning"
        archive = runs / method / f"seed{config['seed']}" / "predictions" / f"mstcn__{evaluation.stem}.npz"
        counts[mode] = prediction_counts(dataset, held, archive)[None]

    # Re-score the frozen mixed-error reference on the same labels and device.
    _, model = load_run(args.reference_run, args.device)
    key = {"dataset": config["dataset"], "split": config["split"], "eval_set": evaluation.stem, "seed": config["seed"]}
    for name, spec in (("gt", "gt"), ("mstcn", predicted)):
        scores, predictions = evaluate(model, dataset, held, parse_source(spec, dataset), config["len_scale"], args.device)
        if name == "mstcn":
            counts["all"] = counts_by_video(dataset, held, predictions, args.reference_run)[None]
        append_results(csv_path, [dict(key, method=config["method"], obs_source=name, alpha=a, beta=b, moc=round(s, 4))
                                  for (a, b), s in scores.items()])
    with csv_path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if all(r[k] == str(v) for k, v in key.items())]
    summary = []
    for method, profile in profiles.items():
        record = {"method": method, "mode": profile["mode"], "matched_both": profile["matched"],
                  "frame_error": profile["achieved"]["frame_error"], "segment_ratio": profile["achieved"]["segment_ratio"]}
        residual = abs(record["frame_error"] - profile["target"]["frame_error"])
        record["frame_error_matched"] = residual <= profile["tolerances"]["frame_error"]
        for name in ("gt", "mstcn"):
            values = {(float(r["alpha"]), float(r["beta"])): float(r["moc"]) for r in rows
                      if r["method"] == method and r["obs_source"] == name}
            if set(values) != {(a, b) for a in ALPHAS for b in BETAS}:
                raise ValueError(f"incomplete {method}/{name} horizon grid")
            record[name + "_moc"] = mean(values.values())
        summary.append(record)
    subjects = [SUBJECT_OF[config["dataset"]](video) for video in held]
    comparisons = []
    for reference, variant in (("all", "boundary"), ("all", "class"), ("boundary", "class")):
        difference, draws = paired_bootstrap(counts[reference], counts[variant], subjects, repeats=2000, seed=0)
        comparisons.append({"variant": variant, "reference": reference, "difference_points": difference,
                            "ci95": np.quantile(draws, [.025, .975]).tolist()})
    write_json(out / "summary.json", {**key, "phase": config["phase"], "p": config["p"], "epochs": config["epochs"],
               "training_videos": len(members), "evaluation_videos": len(held), "prefixes": base["target"]["n_prefixes"],
               "target_frame_error": base["target"]["frame_error"], "target_segment_ratio": base["target"]["segment_ratio"],
               "reference_run": str(args.reference_run), "methods": summary, "paired_mstcn_comparisons": comparisons,
               "bootstrap_unit": "subject", "subjects": len(set(subjects)), "bootstrap_repeats": 2000, "bootstrap_seed": 0})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path, help="selected B1 checkpoint directory")
    parser.add_argument("--output", type=Path, default=Path("results/diagnostics"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/diagnostics"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    config = json.loads((args.reference_run / "config.json").read_text())
    out = args.output / config["dataset"] / f"split{config['split']}" / config["phase"] / "corruption" / f"seed{config['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, config, out)
    print(out / "summary.json")


if __name__ == "__main__":
    main()
