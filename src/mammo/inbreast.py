"""INbreast parsing: DICOM -> 8-bit PNG, XML (plist) lesion annotations, ACR density labels.

Expected layout (official INbreast release)::

    <inbreast_root>/
        AllDICOMs/20586908_6c613a14b80a8591_MG_R_CC_ANON.dcm
        AllXML/20586908.xml
        INbreast.csv   (or INbreast.xls / .xlsx)
        annotated_ids.txt   (optional, see below)

If only part of ``AllXML`` is available, ``annotated_ids.txt`` lists (one file id per line) every
image that has an XML in the full release. Images on that list whose XML is missing are marked
``annotated: False`` so they are kept for density classification but never used as lesion-free
detection samples. Without the file every image without an XML is treated as normal.

File names encode ``<file_id>_<patient_hash>_MG_<laterality>_<view>_ANON.dcm``; the patient
hash is used to split the data at patient level.
"""

from __future__ import annotations

import plistlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .clusters import calc_cfg, cluster_lesions
from .config import ACR_TO_LETTER
from .io_utils import imwrite, normalize_to_uint8, read_dicom, save_json

FNAME_RE = re.compile(
    r"^(?P<file_id>\d+)_(?P<patient>[0-9a-zA-Z]+)_MG_(?P<lat>[LR])_(?P<view>[A-Z]+)", re.IGNORECASE
)
_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


# ----------------------------------------------------------------------------- XML
def _parse_point(text: str) -> tuple[float, float] | None:
    nums = _FLOAT_RE.findall(str(text))
    if len(nums) < 2:
        return None
    return float(nums[0]), float(nums[1])


def parse_xml(path: str | Path) -> list[dict]:
    """Return ``[{"name": str, "points": np.ndarray (N, 2)}]`` for every ROI in the file."""
    with open(path, "rb") as f:
        data = plistlib.load(f)
    rois = []
    for image in data.get("Images", []):
        for roi in image.get("ROIs", []):
            pts = [p for p in (_parse_point(s) for s in roi.get("Point_px", [])) if p is not None]
            if not pts:
                continue
            rois.append({"name": str(roi.get("Name", "")).strip(), "points": np.asarray(pts, np.float32)})
    return rois


def roi_to_box(points: np.ndarray, point_box: float, min_box: float, width: int, height: int) -> list[float]:
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = x2 - x1, y2 - y1
    if len(points) == 1:
        bw = bh = point_box
    bw, bh = max(bw, min_box), max(bh, min_box)
    box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
    return [
        float(np.clip(box[0], 0, width)),
        float(np.clip(box[1], 0, height)),
        float(np.clip(box[2], 0, width)),
        float(np.clip(box[3], 0, height)),
    ]


# ----------------------------------------------------------------------------- CSV / XLS
def _find_metadata_file(root: Path, name: str | None) -> Path:
    if name:
        p = Path(name)
        p = p if p.is_absolute() else root / p
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    for pattern in ("INbreast*.csv", "INbreast*.xlsx", "INbreast*.xls", "*.csv", "*.xls*"):
        hits = sorted(root.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"INbreast metadata (csv/xls) not found in {root}")


def load_metadata_table(root: Path, name: str | None, sep: str = ";") -> dict[str, dict]:
    """Map ``file_id -> {"acr": int|None, "birads": str|None}`` from the INbreast table."""
    import pandas as pd

    path = _find_metadata_file(root, name)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, sep=sep, dtype=str)
        if df.shape[1] == 1:  # wrong separator -> sniff
            df = pd.read_csv(path, sep=None, engine="python", dtype=str)
    else:
        df = pd.read_excel(path, dtype=str)

    cols = {re.sub(r"[^a-z]", "", c.lower()): c for c in df.columns}
    fcol = cols.get("filename")
    acol = cols.get("acr")
    bcol = cols.get("birads")
    if fcol is None or acol is None:
        raise ValueError(f"Could not find 'File Name' / 'ACR' columns in {path}: {list(df.columns)}")

    table = {}
    for _, row in df.iterrows():
        fid = str(row[fcol]).strip().split(".")[0]
        if not fid.isdigit():
            continue
        acr_raw = str(row[acol]).strip()
        acr = int(float(acr_raw)) if re.fullmatch(r"\d+(\.0)?", acr_raw) else None
        table[fid] = {
            "acr": acr if acr in ACR_TO_LETTER else None,
            "birads": None if bcol is None or str(row[bcol]) == "nan" else str(row[bcol]).strip(),
        }
    return table


def load_annotated_ids(root: Path, name: str | None) -> set[str] | None:
    """File ids that have an XML in the full release, or ``None`` if no list is available."""
    if name:
        p = Path(name)
        p = p if p.is_absolute() else root / p
        if not p.exists():
            raise FileNotFoundError(p)
    else:
        p = root / "annotated_ids.txt"
        if not p.exists():
            return None
    ids = {line.strip() for line in p.read_text(encoding="utf-8").splitlines()}
    return {i for i in ids if i and not i.startswith("#")}


# ----------------------------------------------------------------------------- main step
def prepare_inbreast(cfg: dict) -> Path:
    """Convert INbreast to PNG + ``metadata.json`` with lesion boxes in pixel coordinates."""
    icfg = cfg["inbreast"]
    root = Path(cfg["paths"]["inbreast_root"])
    dicom_dir = root / icfg.get("dicom_dir", "AllDICOMs")
    xml_dir = root / icfg.get("xml_dir", "AllXML")
    out_dir = Path(cfg["paths"]["interim"])
    img_dir = out_dir / "images"

    dicoms = sorted(dicom_dir.rglob("*.dcm")) if dicom_dir.exists() else sorted(root.rglob("*.dcm"))
    if not dicoms:
        raise FileNotFoundError(f"No DICOM files under {root}")
    xml_files = {p.stem: p for p in (xml_dir.rglob("*.xml") if xml_dir.exists() else root.rglob("*.xml"))}
    table = load_metadata_table(root, icfg.get("metadata_file"), icfg.get("csv_sep", ";"))
    expected_xml = load_annotated_ids(root, icfg.get("annotated_ids_file"))

    name_to_class = {}
    for cls_idx, (cls_name, aliases) in enumerate(icfg["classes"].items()):
        for alias in aliases:
            name_to_class[alias.lower()] = (cls_idx, cls_name)

    classes = list(icfg["classes"].keys())
    ccfg = calc_cfg(cfg)
    calc_idx = classes.index("calcification") if "calcification" in classes else None
    clustering = ccfg["mode"] == "cluster" and calc_idx is not None
    spacing = float(icfg.get("pixel_spacing_mm", 0.07))

    records, ignored_names, class_counts = [], Counter(), Counter()
    final_counts, n_ignore = Counter(), 0
    for dcm in tqdm(dicoms, desc="INbreast -> PNG"):
        m = FNAME_RE.match(dcm.name)
        if not m:
            print(f"[warn] unexpected file name, skipped: {dcm.name}")
            continue
        fid = m["file_id"]
        raw = read_dicom(dcm)
        img = normalize_to_uint8(raw, tuple(icfg.get("intensity_percentiles", (0.5, 99.5))))
        h, w = img.shape
        imwrite(img_dir / f"{fid}.png", img)

        lesions = []
        # an image whose XML should exist but is missing or unreadable has unknown lesions
        annotated = fid in xml_files or expected_xml is None or fid not in expected_xml
        if fid in xml_files:
            try:
                rois = parse_xml(xml_files[fid])
            except Exception as exc:  # noqa: BLE001 - a broken XML should not stop the run
                print(f"[warn] could not parse {xml_files[fid].name}: {exc} - excluded from detection")
                rois = []
                annotated = False
            for roi in rois:
                hit = name_to_class.get(roi["name"].lower())
                if hit is None:
                    ignored_names[roi["name"]] += 1
                    continue
                box = roi_to_box(roi["points"], icfg["point_box_size"], icfg["min_box_size"], w, h)
                if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                    continue
                lesions.append({"cls": hit[0], "name": roi["name"], "box": box})
                class_counts[hit[1]] += 1

        ignore = []
        if clustering:
            lesions, ignore = cluster_lesions(lesions, calc_idx, spacing, ccfg, w, h)
            n_ignore += len(ignore)
        for l in lesions:
            final_counts[classes[l["cls"]]] += 1

        meta = table.get(fid, {})
        acr = meta.get("acr")
        records.append(
            {
                "id": fid,
                "patient": m["patient"],
                "laterality": m["lat"].upper(),
                "view": m["view"].upper(),
                "acr": acr,
                "density": ACR_TO_LETTER.get(acr) if acr else None,
                "birads": meta.get("birads"),
                "width": w,
                "height": h,
                "image": f"images/{fid}.png",
                "annotated": annotated,
                "lesions": lesions,
                "ignore": ignore,
            }
        )

    save_json(
        out_dir / "metadata.json",
        {"classes": classes, "images": records},
    )
    dens = Counter(r["density"] for r in records)
    print(f"\n{len(records)} images, {len({r['patient'] for r in records})} patients")
    print("density:", dict(sorted(dens.items(), key=lambda kv: str(kv[0]))))
    print("annotated ROIs per class:", dict(class_counts))
    if clustering:
        print(f"calcifications grouped into clusters (link {ccfg['distance_mm']} mm, >= {ccfg['min_count']}): "
              f"targets per class {dict(final_counts)}, {n_ignore} isolated groups kept as ignore regions")
    unknown = sum(not r["annotated"] for r in records)
    if unknown:
        print(f"{unknown} images have no lesion annotations (XML missing) - excluded from detection")
    if ignored_names:
        print("ignored ROI names (not mapped in config):", dict(ignored_names))
    return out_dir / "metadata.json"
