"""Download and verify the two public datasets (checksums recorded at first download)."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

DIABETES_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
DIABETES_SHA256 = "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a"
DIABETES_CSV_SHA256 = "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97"
LUNG_URL = "https://vincentarelbundock.github.io/Rdatasets/csv/survival/cancer.csv"
LUNG_SHA256 = "4045e3fee76936bb8bd9312243d7b81b36ed224a12800fcef12e8a361883cfb6"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch(url: str, path: Path) -> None:
    partial = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)


def _check(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise RuntimeError(f"Checksum mismatch for {path}; delete it and download again.")


def download_readmission(root: str | Path) -> Path:
    root = Path(root)
    csv = root / "diabetic_data.csv"
    if not csv.exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "diabetes130.zip"
        _fetch(DIABETES_URL, archive)
        _check(archive, DIABETES_SHA256)
        with zipfile.ZipFile(archive) as z:
            z.extract("diabetic_data.csv", root)
        archive.unlink()
    _check(csv, DIABETES_CSV_SHA256)
    return csv


def download_survival(root: str | Path) -> Path:
    path = Path(root) / "ncctg_lung.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _fetch(LUNG_URL, path)
    _check(path, LUNG_SHA256)
    return path
