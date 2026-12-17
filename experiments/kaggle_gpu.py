"""Prepare 50Salads split 2 tuning inputs and import the segmenters trained on Kaggle."""

import argparse
import csv
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch

from anticipation.artifacts import file_digest, ground_truth_digest, require_matching, write_json
from anticipation.data import Dataset, read_bundle
from segmentation import run_split
from segmentation.predict import load_model


DATA = Path("data/50salads")
FOLDS = Path("folds/50salads/split2/tuning")
MODELS = Path("models/mstcn/50salads/split2/tuning")
NAMES = ("full", "fold0", "fold1", "fold2", "fold3")
PRODUCTS = ("config.json", "log.csv", "model.pt")
MANIFEST = "50salads-input-manifest.json"


def training_bundle(name):
    return FOLDS / ("train.bundle" if name == "full" else f"train_without_{name}.bundle")


def inputs():
    paths = [DATA / "mapping.txt", FOLDS / "folds.json", *(training_bundle(n) for n in NAMES)]
    for video in read_bundle(training_bundle("full")):
        paths.extend((DATA / f"features/{video}.npy", DATA / f"groundTruth/{video}.txt"))
    # Package only the modules actually imported by the model worker.
    for package, modules in {
        "anticipation": ("__init__", "artifacts", "data", "examples", "protocol"),
        "segmentation": ("__init__", "train", "model", "metrics", "predict", "run_split"),
        "experiments": ("__init__", "kaggle_gpu"),
    }.items():
        paths.extend(Path(package) / f"{mod}.py" for mod in modules)
    return sorted(paths)


def hashes(paths):
    return {str(p): file_digest(p) for p in paths}


def prepare(out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        archive = Path(temp) / out.name
        paths = inputs()
        with zipfile.ZipFile(archive, "w") as z:
            for p in paths:
                z.write(p, str(p))
            z.writestr(MANIFEST, json.dumps(hashes(paths), sort_keys=True))
        os.replace(archive, out)
    print(f"Ready for a private Kaggle input: {out} ({out.stat().st_size / 2**30:.2f} GiB)")


def train_remote(source, output):
    if not torch.cuda.is_available():
        raise SystemExit("Enable a GPU accelerator in the Kaggle notebook before running the job.")
    expected = json.loads((source / MANIFEST).read_text())
    output.mkdir(parents=True, exist_ok=True)
    # Keep uploaded features out of notebook outputs. Relative config paths travel back to the queue.
    with tempfile.TemporaryDirectory() as temporary:
        previous = Path.cwd()
        try:
            os.chdir(temporary)
            for folder in ("data", "folds", "segmentation", "anticipation", "experiments"):
                Path(folder).symlink_to(source / folder, target_is_directory=True)
            (output / "models").mkdir(exist_ok=True)
            Path("models").symlink_to(output / "models", target_is_directory=True)
            if hashes(inputs()) != expected:
                raise ValueError("Kaggle input files differ from the prepared package")
            run_split.main(["--dataset", "50salads", "--split", "2", "--phase", "tuning",
                            "--models-only", "--device", "cuda"])
            paths = [MODELS / n / f for n in NAMES for f in PRODUCTS]
            receipt = {"inputs": expected, "outputs": hashes(paths), "gpu": torch.cuda.get_device_name(),
                       "torch": str(torch.__version__), "cuda": torch.version.cuda}
            with tempfile.TemporaryDirectory(dir=output) as temp:
                archive = Path(temp) / "50salads-models.zip"
                with zipfile.ZipFile(archive, "w") as z:
                    for p in paths:
                        z.write(p, str(p))
                    z.writestr("receipt.json", json.dumps(receipt, sort_keys=True))
                os.replace(archive, output / archive.name)
        finally:
            os.chdir(previous)
    print(f"Download {output / '50salads-models.zip'} for the local queue.")


def import_models(archive):
    dataset = Dataset(DATA)
    outputs = [MODELS / n / f for n in NAMES for f in PRODUCTS]
    MODELS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS) as temporary, zipfile.ZipFile(archive) as z:
        stage = Path(temporary)
        names = [str(p) for p in outputs]
        if sorted(z.namelist()) != sorted([*names, "receipt.json"]):
            raise ValueError("Unexpected or incomplete Kaggle output archive")
        receipt = json.loads(z.read("receipt.json"))
        if receipt["inputs"] != hashes(inputs()) or set(receipt["outputs"]) != set(names):
            raise ValueError("Returned models differ from the local split 2 input or output manifest")
        for p in outputs:
            dest = stage / p.relative_to(MODELS)
            dest.parent.mkdir(exist_ok=True)
            with z.open(str(p)) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if file_digest(dest) != receipt["outputs"][str(p)]:
                raise ValueError(f"Checksum mismatch for {p}")
        # Validate the entire return before publishing any model to the CPU queue.
        for n in NAMES:
            bundle = training_bundle(n)
            config = json.loads((stage / n / "config.json").read_text())
            require_matching(config, {"dataset": "50salads", "device": "cuda", "out": str(MODELS / n),
                             "data_root": "data", "bundle": str(bundle), "bundle_sha256": file_digest(bundle),
                             "mapping_sha256": file_digest(DATA / "mapping.txt"), "stages": 4, "epochs": 50,
                             "seed": 1538574472, "lr": .0005, "sample_rate": 2,
                             "ground_truth_sha256": ground_truth_digest(dataset, read_bundle(bundle))}, n)
            with (stage / n / "log.csv").open(newline="") as f:
                if [int(r["epoch"]) for r in csv.DictReader(f)] != list(range(1, 51)):
                    raise ValueError(f"{n}: incomplete training log")
            model = load_model(stage / n, dataset.n_classes, "cpu")
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError(f"{n}: nonfinite weights")
        for n in NAMES:
            dest = MODELS / n
            with run_split.model_lock(dest):
                if dest.exists():
                    print(f"Keeping the existing local training directory {dest}.")
                else:
                    write_json(stage / n / "kaggle.json", {"gpu": receipt["gpu"], "torch": receipt["torch"],
                               "cuda": receipt["cuda"], "model_sha256": receipt["outputs"][str(dest / "model.pt")]})
                    (stage / n).rename(dest)
                    print(f"Installed verified GPU model {dest}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("--out", type=Path, default=Path("results/gpu/50salads-inputs.zip"))
    commands.add_parser("import").add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out)
    else:
        import_models(args.archive)


if __name__ == "__main__":
    main()
