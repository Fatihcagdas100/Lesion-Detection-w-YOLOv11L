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


def whole_dataset_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["datasets"]) / "detection" / NAME


def whole_data_yaml(cfg: dict) -> Path:
    return whole_dataset_dir(cfg) / "data.yaml"


def whole_weights(cfg: dict, stage: str = "base") -> Path:
    return Path(cfg["paths"]["models"]) / "detection" / stage / f"{NAME}.pt"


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
    wcfg = whole_cfg(cfg)
    roi_dir = Path(cfg["paths"]["processed"]) / "roi"
    meta = load_json(roi_dir / "metadata.json")
    classes = meta["classes"]
    gids = whole_class_ids(cfg, classes)
    local = {g: i for i, g in enumerate(gids)}
    splits = load_splits(cfg)
    aug = cfg["augment"]
    max_side = int(wcfg.get("max_side", 1024))
    out = whole_dataset_dir(cfg)
    if out.exists():
        shutil.rmtree(out)

    recs = [r for r in meta["images"] if r.get("annotated", True) and r["id"] in splits]
    stats = {s: Counter() for s in SPLITS}
    for rec in tqdm(recs, desc="whole-breast dataset"):
        split = splits[rec["id"]]
        keep = [l for l in rec["lesions"] if l["cls"] in local]
        boxes = np.array([l["box"] for l in keep], np.float32).reshape(-1, 4)
        cls = np.array([local[l["cls"]] for l in keep], np.int64)
        base = clahe_from_cfg(imread_gray(roi_dir / rec["image"]), cfg, "detection")
        for view in augment_views(aug, split):
            img, b = scaled_view(base, boxes, max_side, *view)
            name = f"{rec['id']}_{view_suffix(*view)}"
            imwrite(out / "images" / split / f"{name}.png", img)
            label = out / "labels" / split / f"{name}.txt"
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
    with open(whole_data_yaml(cfg), "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    summary = {s: dict(stats[s]) for s in SPLITS}
    save_json(out / "summary.json", summary)
    print(f"whole-breast ({', '.join(classes[g] for g in gids)} @ {max_side}px): {len(recs)} images, "
          + ", ".join(f"{s} {stats[s]['images']} ({stats[s]['positive_images']} with lesions)" for s in SPLITS))
    return summary


# ----------------------------------------------------------------------------- training
def build_whole_yolo(cfg: dict):
    from ultralytics import YOLO

    wcfg = whole_cfg(cfg)
    if wcfg.get("arch"):
        return YOLO(wcfg["arch"]).load(wcfg["model"])
    return YOLO(wcfg["model"])


def train_whole(cfg: dict, stage: str = "base") -> Path:
    args = dict(whole_cfg(cfg)["train"])
    args.setdefault("seed", cfg.get("seed", 42))
    args.setdefault("device", resolve_device(cfg))
    model = build_whole_yolo(cfg)
    model.train(data=str(whole_data_yaml(cfg)), project=str(Path(cfg["paths"]["runs"]) / "detection"),
                name=f"{NAME}_{stage}", exist_ok=True, **args)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    dst = whole_weights(cfg, stage)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    print(f"whole-breast detector ({stage}) -> {dst}")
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
