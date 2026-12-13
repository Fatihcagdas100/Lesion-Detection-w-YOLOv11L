"""Whole-breast detector for large lesions (masses), the second scale next to the tile detector.

Tiles keep full resolution, which tiny calcifications need, but a 640 px tile often cuts a mass
in pieces (INbreast masses: median ~320 px, 10% above 650 px at full resolution). This detector
sees the whole ROI crop downscaled to ``whole.max_side`` (masses become ~40-300 px) and learns only
``whole.classes``. At inference those classes are taken from this model, the rest from the tiles
(see :func:`mammo.evaluation.combined_predict`).

Class ids inside this model's dataset are local (0..k-1 over ``whole.classes``); predictions are
mapped back to the global ids of ``metadata.json`` classes.
"""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from .config import resolve_device
from .io_utils import imread_gray, imwrite, load_json, save_json, to_bgr
from .preprocess import augment_views, clahe_from_cfg, resize_max_side, view_boxes, view_image, view_suffix
from .splits import SPLITS, load_splits
from .tiling import to_yolo_lines

NAME = "whole"
PRETRAIN = "whole_pretrain"


# ----------------------------------------------------------------------------- config / paths
def whole_cfg(cfg: dict) -> dict:
    return cfg.get("whole") or {}


def whole_enabled(cfg: dict) -> bool:
    return bool(whole_cfg(cfg).get("enabled", False))


def whole_class_ids(cfg: dict, classes: list[str]) -> list[int]:
    """Global class ids handled by the whole-breast detector, in ``whole.classes`` order."""
    names = whole_cfg(cfg).get("classes", ["mass"])
    missing = [n for n in names if n not in classes]
    if missing:
        raise ValueError(f"whole.classes {missing} not in dataset classes {classes}")
    return [classes.index(n) for n in names]


def whole_dataset_dir(cfg: dict, name: str = NAME) -> Path:
    return Path(cfg["paths"]["datasets"]) / "detection" / name


def whole_data_yaml(cfg: dict, name: str = NAME) -> Path:
    return whole_dataset_dir(cfg, name) / "data.yaml"


def whole_weights(cfg: dict, stage: str = "base", name: str = NAME) -> Path:
    return Path(cfg["paths"]["models"]) / "detection" / stage / f"{name}.pt"


# ----------------------------------------------------------------------------- geometry
def scaled_view(img: np.ndarray, boxes: np.ndarray, max_side: int, hflip: bool = False, angle: int = 0):
    """Downscale a grey ROI crop to ``max_side`` and apply a view; boxes follow both steps."""
    h, w = img.shape[:2]
    small, scale = resize_max_side(img, max_side)
    sh, sw = small.shape[:2]
    # exact per-axis factors: rounding the resized size changes the scale slightly
    b = np.asarray(boxes, np.float32).reshape(-1, 4) * np.array([sw / w, sh / h, sw / w, sh / h], np.float32)
    return view_image(small, hflip, angle), view_boxes(b, sw, sh, hflip, angle)


# ----------------------------------------------------------------------------- dataset
def build_whole_dataset(cfg: dict) -> dict:
    """ROI crop -> CLAHE -> downscale -> flips + 90 degree rotations -> YOLO labels (``whole.classes`` only).

    Every annotated image is kept, also those without a mass: they teach the model what normal
    tissue and calcification-only breasts look like at this scale.
    """
    roi_dir = Path(cfg["paths"]["processed"]) / "roi"
    meta = load_json(roi_dir / "metadata.json")
    splits = load_splits(cfg)
    items = [(r, roi_dir, splits[r["id"]]) for r in meta["images"] if r.get("annotated", True) and r["id"] in splits]
    return _write_dataset(cfg, meta["classes"], items, NAME, offline_views=True)


def build_pretrain_dataset(cfg: dict, sources=("cbis", "vindr")) -> dict:
    """Pre-training set: external datasets as ``train`` (one view each, online augmentation only),
    INbreast val / test (original view) for model selection and a sanity check."""
    from .external import external_dir

    roi_dir = Path(cfg["paths"]["processed"]) / "roi"
    meta = load_json(roi_dir / "metadata.json")
    classes = meta["classes"]
    splits = load_splits(cfg)
    items = []
    for name in sources:
        d = external_dir(cfg, name)
        if not (d / "metadata.json").exists():
            print(f"[skip] {d / 'metadata.json'} not found - run `python main.py external-{name}` first")
            continue
        ext = load_json(d / "metadata.json")
        if ext["classes"] != classes:
            raise ValueError(f"{name}: classes {ext['classes']} != {classes}")
        items += [(r, d, "train") for r in ext["images"]]
    items += [(r, roi_dir, splits[r["id"]]) for r in meta["images"]
              if r.get("annotated", True) and splits.get(r["id"]) in ("val", "test")]
    return _write_dataset(cfg, classes, items, PRETRAIN, offline_views=False)


def _write_dataset(cfg: dict, classes: list[str], items, name: str, offline_views: bool) -> dict:
    """Write ``(record, image_root, split)`` items as a YOLO dataset of downscaled whole breasts."""
    wcfg = whole_cfg(cfg)
    gids = whole_class_ids(cfg, classes)
    local = {g: i for i, g in enumerate(gids)}
    aug = cfg["augment"]
    max_side = int(wcfg.get("max_side", 1024))
    out = whole_dataset_dir(cfg, name)
    if out.exists():
        shutil.rmtree(out)

    stats = {s: Counter() for s in SPLITS}
    for rec, root, split in tqdm(items, desc=f"{name} dataset"):
        keep = [l for l in rec["lesions"] if l["cls"] in local]
        boxes = np.array([l["box"] for l in keep], np.float32).reshape(-1, 4)
        cls = np.array([local[l["cls"]] for l in keep], np.int64)
        base = clahe_from_cfg(imread_gray(root / rec["image"]), cfg, "detection")
        views = augment_views(aug, split) if offline_views else [(False, 0)]
        for view in views:
            img, b = scaled_view(base, boxes, max_side, *view)
            stem = f"{rec['id']}_{view_suffix(*view)}"
            imwrite(out / "images" / split / f"{stem}.png", img)
            label = out / "labels" / split / f"{stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(to_yolo_lines(b, cls, img.shape[1], img.shape[0])), encoding="utf-8")
            stats[split]["images"] += 1
            stats[split]["positive_images" if len(b) else "negative_images"] += 1
            for c in cls:
                stats[split][f"boxes_{classes[gids[int(c)]]}"] += 1

    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    data = {"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
            "names": {i: classes[g] for i, g in enumerate(gids)}}
    with open(whole_data_yaml(cfg, name), "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    summary = {s: dict(stats[s]) for s in SPLITS}
    save_json(out / "summary.json", summary)
    print(f"{name} ({', '.join(classes[g] for g in gids)} @ {max_side}px): {len(items)} images, "
          + ", ".join(f"{s} {stats[s]['images']} ({stats[s]['positive_images']} with lesions)" for s in SPLITS))
    return summary


# ----------------------------------------------------------------------------- training
def build_whole_yolo(cfg: dict, init: str | Path | None = None):
    """``init``: start from these weights (e.g. the pre-trained model) instead of ``whole.model``."""
    from ultralytics import YOLO

    wcfg = whole_cfg(cfg)
    if init is not None:
        return YOLO(str(init))
    if wcfg.get("arch"):
        return YOLO(wcfg["arch"]).load(wcfg["model"])
    return YOLO(wcfg["model"])


def train_whole(cfg: dict, stage: str = "base", pretrain: bool = False, init: str | Path | None = None) -> Path:
    """Train on INbreast (default) or on the external pre-training set (``pretrain``).

    ``init`` fine-tunes from existing weights, e.g. ``models/detection/base/whole_pretrain.pt``.
    """
    wcfg = whole_cfg(cfg)
    name = PRETRAIN if pretrain else NAME
    args = dict(wcfg["train"])
    if pretrain:
        args.update(wcfg.get("pretrain_train") or {})
    elif init is not None:
        args.update(wcfg.get("finetune_train") or {})
    args.setdefault("seed", cfg.get("seed", 42))
    args.setdefault("device", resolve_device(cfg))
    model = build_whole_yolo(cfg, init)
    model.train(data=str(whole_data_yaml(cfg, name)), project=str(Path(cfg["paths"]["runs"]) / "detection"),
                name=f"{name}_{stage}", exist_ok=True, **args)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    dst = whole_weights(cfg, stage, name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    print(f"{name} detector ({stage}) -> {dst}")
    return dst


# ----------------------------------------------------------------------------- inference
def whole_predict(model, img: np.ndarray, cfg: dict, global_ids: list[int], conf: float | None = None,
                  iou: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict on the downscaled grey ROI crop; boxes in crop coordinates, global class ids."""
    wcfg, icfg = whole_cfg(cfg), cfg["inference"]
    conf = icfg["conf"] if conf is None else conf
    iou = icfg["iou"] if iou is None else iou
    h, w = img.shape[:2]
    small, _ = resize_max_side(img, int(wcfg.get("max_side", 1024)))
    sh, sw = small.shape[:2]
    r = model.predict(to_bgr(small), imgsz=int(wcfg["train"]["imgsz"]), conf=conf, iou=iou,
                      device=resolve_device(cfg), verbose=False)[0]
    if len(r.boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    boxes = r.boxes.xyxy.cpu().numpy() * np.array([w / sw, h / sh, w / sw, h / sh], np.float32)
    ids = np.asarray(global_ids)[r.boxes.cls.cpu().numpy().astype(int)]
    return boxes.astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32), ids
