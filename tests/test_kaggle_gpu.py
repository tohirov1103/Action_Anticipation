import csv
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch

from anticipation.artifacts import file_digest, ground_truth_digest, write_json
from anticipation.data import Dataset, read_bundle
from experiments import kaggle_gpu as gpu
from segmentation.model import MultiStageModel


class KaggleTransferTest(unittest.TestCase):
    def test_round_trip_checks_all_models_before_publication_and_preserves_local_work(self):
        project = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.addCleanup(os.chdir, project)
            os.chdir(root)
            for name in ("anticipation", "segmentation", "experiments"):
                Path(name).symlink_to(project / name, target_is_directory=True)
            gpu.FOLDS.mkdir(parents=True)
            (gpu.DATA / "features").mkdir(parents=True)
            (gpu.DATA / "groundTruth").mkdir()
            (gpu.DATA / "mapping.txt").write_text("0 idle\n1 active\n")
            (gpu.FOLDS / "folds.json").write_text('{"k":4}')
            for n in gpu.NAMES:
                gpu.training_bundle(n).write_text("sample.txt\n")
            (gpu.DATA / "features/sample.npy").write_bytes(b"synthetic test input")
            (gpu.DATA / "groundTruth/sample.txt").write_text("idle\nactive\n")
            gpu.prepare(Path("inputs.zip"))
            mounted = root / "mounted"
            with zipfile.ZipFile("inputs.zip") as z:
                z.extractall(mounted)
            self.assertFalse((mounted / "models").exists())

            def fixture_weights(options):
                self.assertIn("--models-only", options)
                dataset = Dataset(gpu.DATA)
                model = MultiStageModel(dataset.n_classes)
                for n in gpu.NAMES:
                    dest = gpu.MODELS / n
                    bundle = gpu.training_bundle(n)
                    write_json(dest / "config.json", {"dataset": "50salads", "out": str(dest),
                               "device": "cuda", "data_root": "data", "stages": 4, "epochs": 50,
                               "seed": 1538574472, "lr": .0005, "sample_rate": 2, "bundle": str(bundle),
                               "bundle_sha256": file_digest(bundle), "mapping_sha256": file_digest(gpu.DATA / "mapping.txt"),
                               "ground_truth_sha256": ground_truth_digest(dataset, read_bundle(bundle))})
                    with (dest / "log.csv").open("w") as f:
                        writer = csv.writer(f)
                        writer.writerow(["epoch"])
                        writer.writerows([i] for i in range(1, 51))
                    torch.save(model.state_dict(), dest / "model.pt")

            output = root / "output"
            with patch.object(torch.cuda, "is_available", return_value=True), \
                 patch.object(torch.cuda, "get_device_name", return_value="test fixture"), \
                 patch.object(gpu.run_split, "main", side_effect=fixture_weights):
                gpu.train_remote(mounted, output)
            archive = output / "50salads-models.zip"
            with zipfile.ZipFile(archive) as src, zipfile.ZipFile("damaged.zip", "w") as dst:
                for name in src.namelist():
                    data = src.read(name)
                    if name.endswith("fold3/model.pt"):
                        data = b"corrupt"
                    dst.writestr(name, data)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                gpu.import_models(Path("damaged.zip"))
            self.assertFalse((gpu.MODELS / "full").exists())
            local = gpu.MODELS / "fold0"
            local.mkdir()
            (local / "checkpoint.pt").write_bytes(b"local progress")
            gpu.import_models(archive)
            self.assertEqual((local / "checkpoint.pt").read_bytes(), b"local progress")
            self.assertFalse((local / "model.pt").exists())
            for n in ("full", "fold1", "fold2", "fold3"):
                installed = gpu.MODELS / n
                self.assertTrue((installed / "model.pt").is_file())
                self.assertEqual(json.loads((installed / "kaggle.json").read_text())["gpu"], "test fixture")
            gpu.import_models(archive)
