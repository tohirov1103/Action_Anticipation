"""Resume the MS-TCN release download and extract only the requested datasets.

python -m experiments.download --datasets breakfast 50salads
An existing archive can be supplied with --archive; --extract-only avoids network access.
"""

import argparse
import fcntl
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL = "https://zenodo.org/api/records/3625992/files/data.zip/content"
CHUNK_SIZE = 4 * 1024 * 1024
RESUME_OVERLAP = 64 * 1024


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(destination.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"a transfer for {destination} is already running") from None
        _download(url, destination)


def _download(url, destination):
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.exists():
        if zipfile.is_zipfile(destination):
            return
        if partial.exists():
            raise ValueError(f"both {destination} and {partial} contain unfinished transfers")
        with destination.open("rb") as stream:
            if not b"PK\x03\x04".startswith(stream.read(4)):
                raise ValueError(f"{destination} does not begin with a ZIP local file header")
        partial = destination
    elif partial.exists() and zipfile.is_zipfile(partial):
        partial.replace(destination)
        return
    offset = partial.stat().st_size if partial.exists() else 0
    request_start = max(0, offset - RESUME_OVERLAP)
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={request_start}-"
        print(f"Resuming {partial} at byte {offset}", flush=True)
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        status = getattr(response, "status", None) or 200
        length = response.headers.get("Content-Length")
        total = int(length) if length is not None else None
        if status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise ValueError("download server returned an invalid Content-Range")
            start, end, total = map(int, match.groups())
            if start != request_start or not start <= end < total or (length is not None and int(length) != end - start + 1):
                raise ValueError("download server returned an unexpected range")
            response_end = end + 1
        elif status == 200:
            start = 0
            response_end = total
        else:
            raise ValueError(f"unexpected download response status {status}")
        if offset:
            # Validate the overlap, or the entire saved prefix if the server ignored Range.
            with partial.open("rb") as saved:
                saved.seek(start)
                remaining = offset - start
                while remaining:
                    chunk = response.read(min(CHUNK_SIZE, remaining))
                    if not chunk or saved.read(len(chunk)) != chunk:
                        raise ValueError("remote file differs from the saved download prefix")
                    remaining -= len(chunk)
        downloaded, last_report = offset, offset
        with partial.open("ab") as stream:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                if response_end is not None and downloaded + len(chunk) > response_end:
                    raise ValueError("response exceeds its declared byte range")
                stream.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_report >= 256 * 1024 * 1024:
                    print(f"Downloaded {downloaded / 1024 ** 3:.2f} GiB", flush=True)
                    last_report = downloaded
    if (total is not None and downloaded != total) or not zipfile.is_zipfile(partial):
        raise ValueError(f"{partial}: download is incomplete; rerun to resume")
    if partial != destination:
        partial.replace(destination)


def extract(archive, data_root, datasets):
    """Validate ZIP paths and CRC before replacing each file; never extract unrelated files."""
    data_root = Path(data_root).resolve()
    with zipfile.ZipFile(archive) as source:
        selected = []
        for info in source.infolist():
            parts = PurePosixPath(info.filename).parts
            if not parts or parts[0] != "data" or len(parts) < 3 or parts[1] not in datasets or info.is_dir():
                continue
            if ".." in parts or "\\" in info.filename or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"unsafe archive member {info.filename}")
            target = data_root.joinpath(*parts[1:])
            if not target.resolve().is_relative_to(data_root):
                raise ValueError(f"archive member escapes destination: {info.filename}")
            selected.append((info, target))
        if not selected or any(not any(PurePosixPath(info.filename).parts[1] == name for info, _ in selected) for name in datasets):
            raise ValueError("archive does not contain every requested dataset")
        for info, target in selected:
            if target.exists() and target.stat().st_size == info.file_size:
                # Check CRC; a partial/corrupted existing file must not be treated as complete.
                import zlib
                crc = 0
                with target.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        crc = zlib.crc32(chunk, crc)
                if crc == info.CRC:
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as work:
                temporary = Path(work) / "member"
                with source.open(info) as reader, temporary.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, 1024 * 1024)
                temporary.replace(target)
        print(f"Verified/extracted {len(selected)} files to {data_root}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["breakfast", "50salads"], default=["breakfast", "50salads"])
    parser.add_argument("--archive", default="data/ms-tcn-release.zip")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--sha256", help="optional independently obtained release checksum")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.extract_only:
        download(args.url, args.archive)
    if args.sha256:
        from anticipation.artifacts import file_digest
        if file_digest(args.archive) != args.sha256.lower():
            raise ValueError("archive SHA-256 mismatch")
    extract(args.archive, args.data_root, args.datasets)


if __name__ == "__main__":
    main()
