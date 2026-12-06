"""Image / JSON I/O helpers (unicode-path safe on Windows)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def imread_gray(path: str | Path, percentiles: tuple[float, float] = (0.5, 99.5)) -> np.ndarray:
    """Read an image (PNG/JPG/TIFF or DICOM) as single-channel uint8. Works with non-ASCII paths."""
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        return normalize_to_uint8(read_dicom(path), tuple(percentiles))
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Could not read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = normalize_to_uint8(img.astype(np.float32))
    return img


def imwrite(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Could not encode image for: {path}")
    buf.tofile(str(path))


def read_dicom(path: str | Path) -> np.ndarray:
    """Return the raw DICOM pixel array as float32 (MONOCHROME1 is inverted)."""
    import pydicom

    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


def normalize_to_uint8(arr: np.ndarray, percentiles: tuple[float, float] = (0.5, 99.5)) -> np.ndarray:
    """Percentile window computed on foreground (non-background) pixels."""
    arr = arr.astype(np.float32)
    fg = arr[arr > arr.min()]
    if fg.size < 100:
        fg = arr.ravel()
    lo, hi = np.percentile(fg, percentiles)
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max()) or 1.0
    out = (arr - lo) / max(hi - lo, 1e-6)
    out = 1.0 + np.clip(out, 0.0, 1.0) * 254.0  # foreground -> [1, 255]
    out[arr <= arr.min()] = 0.0  # background stays exactly 0
    return (out + 0.5).astype(np.uint8)


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
