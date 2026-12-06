"""Create a tiny synthetic dataset in the INbreast layout for smoke-testing the pipeline.

    python tests/make_synthetic_inbreast.py <out_dir> [--patients 16]

Produces ``AllDICOMs/*.dcm``, ``AllXML/*.xml`` (plist) and ``INbreast.csv``. The images are
fake (an ellipse "breast" with bright blobs/dots), so only use it to check that the code runs.
"""

from __future__ import annotations

import argparse
import plistlib
from pathlib import Path

import cv2
import numpy as np


def _write_dicom(path: Path, arr: np.ndarray) -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "MG"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 14
    ds.HighBit = 13
    ds.PixelRepresentation = 0
    ds.PixelData = arr.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def make(out: Path, n_patients: int = 16, size=(1400, 1000), seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    (out / "AllDICOMs").mkdir(parents=True, exist_ok=True)
    (out / "AllXML").mkdir(parents=True, exist_ok=True)
    rows = ["Patient ID;Patient age;Laterality;View;Acquisition date;File Name;ACR;Bi-Rads"]
    fid = 20586900
    H, W = size
    for p in range(n_patients):
        patient = rng.bytes(8).hex()
        acr = p % 4 + 1
        for view in ("CC", "MLO"):
            fid += 1
            img = np.zeros((H, W), np.float32)
            cv2.ellipse(img, (0, H // 2), (int(W * 0.75), int(H * 0.42)), 0, -90, 90, 1.0, -1)
            noise = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 6 + 4 * acr)
            img = img * (1500 + 1500 * acr * noise / noise.max())
            rois = []
            for _ in range(int(rng.integers(1, 3))):  # masses
                cx, cy, r = int(rng.integers(100, W // 2)), int(rng.integers(H // 4, 3 * H // 4)), int(rng.integers(30, 70))
                blob = np.zeros_like(img)
                cv2.circle(blob, (cx, cy), r, 900.0, -1)
                img += cv2.GaussianBlur(blob, (0, 0), 4)
                pts = [f"({cx + r * np.cos(t):.2f}, {cy + r * np.sin(t):.2f})" for t in np.linspace(0, 2 * np.pi, 24)]
                rois.append({"Name": "Mass", "NumberOfPoints": len(pts), "Point_px": pts})
            for _ in range(int(rng.integers(3, 8))):  # point calcifications
                cx, cy = int(rng.integers(60, W // 2)), int(rng.integers(H // 4, 3 * H // 4))
                cv2.circle(img, (cx, cy), 3, float(img[cy, cx]) + 2500.0, -1)
                rois.append({"Name": "Calcification", "NumberOfPoints": 1, "Point_px": [f"({cx}.0, {cy}.0)"]})
            _write_dicom(out / "AllDICOMs" / f"{fid}_{patient}_MG_L_{view}_ANON.dcm", np.clip(img, 0, 16383))
            with open(out / "AllXML" / f"{fid}.xml", "wb") as f:
                plistlib.dump({"Images": [{"ImageIndex": 0, "NumberOfROIs": len(rois), "ROIs": rois}]}, f)
            rows.append(f"removed;50;L;{view};201001;{fid};{acr};4")
    (out / "INbreast.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"synthetic INbreast with {2 * n_patients} images -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--patients", type=int, default=16)
    a = ap.parse_args()
    make(a.out, a.patients)
