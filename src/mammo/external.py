"""External mammography datasets (CBIS-DDSM, VinDr-Mammo) in the INbreast ``metadata.json`` format.

Used for pre-training: the detectors first learn masses / calcification clusters on these larger
sets, then are fine-tuned and always evaluated on INbreast. Every converted image is cropped to the
breast (Otsu box, lesions always kept) and downscaled to ``external.max_side``; boxes follow.

Output per dataset: ``<paths.external>/<name>/images/*.png`` and ``metadata.json`` with the same
record fields as INbreast (``lesions``, ``ignore``, ``density`` ...) plus ``source``,
``orig_split`` and ``pixel_spacing_mm`` (after downscaling).

Class names follow ``inbreast.classes`` (``mass``, ``calcification``); calcification boxes of both
datasets are region / cluster boxes, matching ``calcification.mode: cluster``.
"""

from __future__ import annotations

import ast
import csv
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .config import ACR_TO_LETTER
from .io_utils import imread_gray, imwrite, save_json
from .preprocess import breast_bbox_film, breast_bbox_otsu, resize_max_side

CBIS_SPACING_MM = 0.05  # DDSM scanners: 42-50 um
VINDR_CLASSES = {"Mass": "mass", "Suspicious Calcification": "calcification"}


def external_dir(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"].get("external", "data/external")) / name


def crop_and_scale(img: np.ndarray, boxes: np.ndarray, max_side: int, film: bool = False):
    """Breast crop (Otsu, or the film variant) grown to keep every box, then downscale.

    Returns ``(img, boxes, scale)``."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = breast_bbox_film(img) if film else breast_bbox_otsu(img)
    if len(boxes):
        x1, y1 = min(x1, int(np.floor(boxes[:, 0].min()))), min(y1, int(np.floor(boxes[:, 1].min())))
        x2, y2 = max(x2, int(np.ceil(boxes[:, 2].max()))), max(y2, int(np.ceil(boxes[:, 3].max())))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = img[y1:y2, x1:x2]
    small, _ = resize_max_side(crop, max_side)
    sx, sy = small.shape[1] / crop.shape[1], small.shape[0] / crop.shape[0]
    b = (np.asarray(boxes, np.float32).reshape(-1, 4) - np.array([x1, y1, x1, y1], np.float32)) \
        * np.array([sx, sy, sx, sy], np.float32)
    return small, b, (sx + sy) / 2


def mask_box(mask: np.ndarray, shape: tuple[int, int]) -> list[float] | None:
    """Bounding box of a binary ROI mask in full-image coordinates (mask resized if needed)."""
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(mask > 127)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _write_meta(out: Path, classes: list[str], records: list[dict], source: str) -> Path:
    save_json(out / "metadata.json", {"classes": classes, "source": source, "images": records})
    counts = Counter(classes[l["cls"]] for r in records for l in r["lesions"])
    print(f"{source}: {len(records)} images, boxes {dict(counts)}, "
          f"{sum(not r['lesions'] for r in records)} without lesions -> {out}")
    return out / "metadata.json"


# ----------------------------------------------------------------------------- CBIS-DDSM
def convert_cbis(cfg: dict, zip_path: str | Path, csv_dir: str | Path | None = None) -> Path:
    """CBIS-DDSM (Kaggle JPEG release, read straight from the zip) -> metadata.json.

    One record per full mammogram; each abnormality's ROI mask becomes a box (mask bounding box).
    """
    classes = list(cfg["inbreast"]["classes"].keys())
    max_side = int(cfg.get("external", {}).get("max_side", 2048))
    out = external_dir(cfg, "cbis")
    z = zipfile.ZipFile(zip_path)
    names = set(z.namelist())

    def read_csv(name):
        if csv_dir is not None and (Path(csv_dir) / name).exists():
            return list(csv.DictReader(open(Path(csv_dir) / name, encoding="utf-8")))
        member = next(n for n in names if n.endswith("csv/" + name))
        return list(csv.DictReader(z.read(member).decode("utf-8").splitlines()))

    info = read_csv("dicom_info.csv")
    series = defaultdict(list)  # SeriesInstanceUID -> [(description, jpeg path in zip)]
    for x in info:
        p = x["image_path"].replace("CBIS-DDSM/", "", 1)
        if p not in names:
            continue
        series[x["SeriesInstanceUID"]].append((x["SeriesDescription"], p))

    def uid(path):
        return path.strip().split("/")[2]

    cases = defaultdict(list)  # full image series uid -> abnormality rows
    for kind in ("mass", "calc"):
        for split in ("train", "test"):
            for r in read_csv(f"{kind}_case_description_{split}_set.csv"):
                r["_split"] = split
                cases[uid(r["image file path"])].append(r)

    def read(member):
        return cv2.imdecode(np.frombuffer(z.read(member), np.uint8), cv2.IMREAD_GRAYSCALE)

    records, problems = [], Counter()
    for full_uid, rows in tqdm(sorted(cases.items()), desc="CBIS-DDSM"):
        if not series.get(full_uid):
            problems["full image missing"] += 1
            continue
        img = read(series[full_uid][0][1])
        boxes, cls, extra = [], [], []
        for r in rows:
            cands = series.get(uid(r["ROI mask file path"]), [])
            # descriptions are sometimes wrong (mask <-> crop): prefer the candidate with the full
            # image size, then the one described as a mask; a smaller mask is resized to the image
            rank = {"ROI mask images": 0, "": 1, "cropped images": 2}
            loaded = [(p, read(p)) for _, p in sorted(cands, key=lambda c: rank.get(c[0], 1))]
            loaded = [(p, m) for p, m in loaded if m is not None]
            same = [m for _, m in loaded if m.shape == img.shape]
            box = None
            for m in same or [m for _, m in loaded[:1]]:
                box = mask_box(m, img.shape[:2])
                if box is not None:
                    break
            if box is not None and not same:
                problems["mask resized"] += 1
            if box is None:
                problems["mask missing"] += 1
                continue
            name = "mass" if r["abnormality type"].strip().lower() == "mass" else "calcification"
            boxes.append(box)
            cls.append(classes.index(name))
            extra.append({"pathology": r["pathology"], "assessment": r["assessment"]})
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        small, b, scale = crop_and_scale(img, boxes, max_side, film=True)
        r0 = rows[0]
        pid = r0["patient_id"]
        lat, view = r0["left or right breast"].strip().upper()[0], r0["image view"].strip().upper()
        rid = f"cbis_{pid}_{lat}_{view}"
        imwrite(out / "images" / f"{rid}.png", small)
        dens = r0.get("breast_density") or r0.get("breast density")
        dens = int(dens) if dens and dens.strip().isdigit() else None
        records.append({
            "id": rid, "patient": f"cbis_{pid}", "laterality": lat, "view": view,
            "acr": dens, "density": ACR_TO_LETTER.get(dens), "width": int(small.shape[1]),
            "height": int(small.shape[0]), "image": f"images/{rid}.png", "annotated": True,
            "lesions": [{"cls": int(c), "name": classes[c], "box": [float(v) for v in bb], **e}
                        for c, bb, e in zip(cls, b, extra)],
            "ignore": [], "source": "cbis", "orig_split": r0["_split"],
            "pixel_spacing_mm": CBIS_SPACING_MM / scale,
        })
    if problems:
        print("problems:", dict(problems))
    return _write_meta(out, classes, records, "cbis")


# ----------------------------------------------------------------------------- VinDr-Mammo
def convert_vindr(cfg: dict, raw_dir: str | Path, csv_dir: str | Path) -> Path:
    """VinDr-Mammo PNGs from ``tools/fetch_vindr.py`` + finding_annotations.csv -> metadata.json."""
    classes = list(cfg["inbreast"]["classes"].keys())
    max_side = int(cfg.get("external", {}).get("max_side", 2048))
    raw_dir, out = Path(raw_dir), external_dir(cfg, "vindr")
    index = {r["image_id"]: r for r in csv.DictReader(open(raw_dir / "images.csv", encoding="utf-8"))}
    findings = defaultdict(list)
    for r in csv.DictReader(open(Path(csv_dir) / "finding_annotations.csv", encoding="utf-8")):
        findings[r["image_id"]].append(r)

    records = []
    for iid, idx in tqdm(sorted(index.items()), desc="VinDr-Mammo"):
        rows = findings.get(iid)
        if not rows or not (raw_dir / "images" / f"{iid}.png").exists():
            continue
        s = float(idx["scale"])
        boxes, cls, extra = [], [], []
        for r in rows:
            cats = set(ast.literal_eval(r["finding_categories"]))
            if r["xmin"] == "":
                continue
            for cat, name in VINDR_CLASSES.items():
                if cat in cats:
                    boxes.append([float(r[k]) * s for k in ("xmin", "ymin", "xmax", "ymax")])
                    cls.append(classes.index(name))
                    extra.append({"birads": r["finding_birads"]})
        img = imread_gray(raw_dir / "images" / f"{iid}.png")
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        small, b, scale = crop_and_scale(img, boxes, max_side)
        r0 = rows[0]
        dens = r0["breast_density"].replace("DENSITY", "").strip()
        rid = f"vindr_{iid}"
        imwrite(out / "images" / f"{rid}.png", small)
        records.append({
            "id": rid, "patient": f"vindr_{r0['study_id']}", "laterality": r0["laterality"],
            "view": r0["view_position"], "acr": None, "density": dens or None,
            "width": int(small.shape[1]), "height": int(small.shape[0]), "image": f"images/{rid}.png",
            "annotated": True,
            "lesions": [{"cls": int(c), "name": classes[c], "box": [float(v) for v in bb], **e}
                        for c, bb, e in zip(cls, b, extra)],
            "ignore": [], "source": "vindr", "orig_split": r0["split"],
            "pixel_spacing_mm": 0.085 / (s * scale),
        })
    return _write_meta(out, classes, records, "vindr")
