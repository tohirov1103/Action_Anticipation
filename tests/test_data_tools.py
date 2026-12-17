"""Data extraction and segmenter interruption recovery."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from anticipation.data import Dataset
from experiments.download import RESUME_OVERLAP, download, extract
from segmentation.train import load_video, train


class DownloadTest(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("data/breakfast/features/toy.npy", b"x" * (2 * RESUME_OVERLAP))
        self.archive = buffer.getvalue()

    def response(self, payload, status, content_range=None):
        response = io.BytesIO(payload)
        response.status = status
        response.headers = {"Content-Length": str(len(payload))}
        if content_range is not None:
            response.headers["Content-Range"] = content_range
        return response

    def test_resume_in_place_after_two_partial_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.zip"
            offset = RESUME_OVERLAP + 17
            path.write_bytes(self.archive[:offset])
            inode = path.stat().st_ino
            for end in (offset + 29, len(self.archive)):
                start = path.stat().st_size - RESUME_OVERLAP
                response = self.response(self.archive[start:end], 206, f"bytes {start}-{end - 1}/{len(self.archive)}")
                with patch("urllib.request.urlopen", return_value=response) as fetch:
                    if end == len(self.archive):
                        download("https://example.com/data.zip", path)
                    else:
                        with self.assertRaisesRegex(ValueError, "incomplete"):
                            download("https://example.com/data.zip", path)
                    self.assertEqual(fetch.call_args.args[0].get_header("Range"), f"bytes={start}-")
                self.assertEqual(path.read_bytes(), self.archive[:end])
            self.assertEqual(inode, path.stat().st_ino)
            self.assertFalse(path.with_suffix(".zip.part").exists())

    def test_ignored_range_checks_entire_prefix_before_appending(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.zip"
            part = path.with_suffix(".zip.part")
            prefix = self.archive[:45]
            part.write_bytes(prefix)
            with patch("urllib.request.urlopen", return_value=self.response(b"z" + self.archive[1:], 200)):
                with self.assertRaisesRegex(ValueError, "differs"):
                    download("https://example.com/data.zip", path)
            self.assertEqual(part.read_bytes(), prefix)
            with patch("urllib.request.urlopen", return_value=self.response(self.archive, 200)):
                download("https://example.com/data.zip", path)
            self.assertEqual(path.read_bytes(), self.archive)
            self.assertFalse(part.exists())

    def test_invalid_range_or_overlap_preserves_existing_zip_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.zip"
            prefix = self.archive[:40]
            path.write_bytes(prefix)
            for payload, header in [(self.archive[5:], f"bytes 5-{len(self.archive)-1}/{len(self.archive)}"),
                                    (b"z" + self.archive[1:], f"bytes 0-{len(self.archive)-1}/{len(self.archive)}")]:
                with self.subTest(header=header), patch("urllib.request.urlopen", return_value=self.response(payload, 206, header)):
                    with self.assertRaises(ValueError):
                        download("https://example.com/data.zip", path)
                    self.assertEqual(path.read_bytes(), prefix)

    def test_extract_repairs_corrupted_files_and_skips_other_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "data.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("data/breakfast/mapping.txt", "0 idle\n")
                stream.writestr("data/50salads/mapping.txt", "0 other\n")
            destination = root / "output"
            extract(archive, destination, ["breakfast"])
            path = destination / "breakfast/mapping.txt"
            path.write_text("xxxxxxx")  # Same byte count; CRC must trigger replacement.
            extract(archive, destination, ["breakfast"])
            self.assertEqual(path.read_text(), "0 idle\n")
            self.assertFalse((destination / "50salads").exists())

    def test_archive_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("data/breakfast/../../escape.txt", "bad")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                extract(archive, root / "output", ["breakfast"])
            self.assertFalse((root / "escape.txt").exists())


class SegmenterCheckpointTest(unittest.TestCase):
    def test_recovered_epoch_matches_continuous_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "features").mkdir()
            (root / "groundTruth").mkdir()
            (root / "mapping.txt").write_text("0 a\n1 b\n")
            rng = np.random.default_rng(3)
            videos = ["first", "second"]
            for video in videos:
                (root / "groundTruth" / f"{video}.txt").write_text("a\n" * 12 + "b\n" * 12)
                np.save(root / "features" / f"{video}.npy", rng.normal(size=(2048, 24)).astype(np.float32))
            dataset = Dataset(root)
            first, second = root / "continuous", root / "resumed"
            first.mkdir()
            second.mkdir()
            continuous = train(dataset, videos, first, 1, 2, .0005, 7, "cpu", stages=1)
            train(dataset, videos, second, 1, 1, .0005, 7, "cpu", stages=1)
            (second / "model.pt").unlink()
            recovered = train(dataset, videos, second, 1, 2, .0005, 7, "cpu", stages=1)
            for key, weight in continuous.state_dict().items():
                torch.testing.assert_close(weight, recovered.state_dict()[key], rtol=0, atol=0)
            np.save(root / "features/first.npy", np.zeros((2048, 23), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "expected floating features"):
                load_video(dataset, "first")


if __name__ == "__main__":
    unittest.main()
