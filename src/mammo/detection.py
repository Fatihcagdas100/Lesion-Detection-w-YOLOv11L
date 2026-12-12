"""Mass / calcification detectors on tiles: one pooled model (default) or one per density.

A detection *group* is either ``"all"`` (every density, ``detection.pooled: true``) or a density
letter ``A``-``D``. Splitting the already small dataset by density leaves too few images per model,
so pooling is the default.
"""

from __future__ import annotations

import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from .config import resolve_device
from .io_utils import imread_gray, imwrite, load_json, save_json
from .metrics import f1, markdown_table
from .preprocess import augment_views, clahe_from_cfg, view_boxes, view_image, view_suffix
from .splits import SPLITS, load_splits
from .tiling import boxes_in_tile, make_tiles, to_yolo_lines

STAGES = ("base", "abc")


POOLED = "all"


# ----------------------------------------------------------------------------- groups / paths
def detection_groups(cfg) -> list[str]:
    """``["all"]`` when pooled, otherwise the configured density letters."""
    dcfg = cfg["detection"]
    return [POOLED] if dcfg.get("pooled", True) else [d.upper() for d in dcfg["densities"]]


def group_for_density(cfg, letter: str | None) -> str:
    return POOLED if cfg["detection"].get("pooled", True) else letter


def group_name(group: str) -> str:
    return POOLED if group == POOLED else f"density_{group}"


def group_label(group: str) -> str:
    return "all densities" if group == POOLED else f"density {group}"


def build_yolo(cfg: dict):
    """YOLO detector from ``detection.model`` weights, optionally on a different ``detection.arch``.

    ``arch`` (e.g. ``yolo26l-p2.yaml``, an extra stride-4 head for tiny calcifications) is built from
    scratch and every matching pretrained layer is transferred from ``model``.
    """
    from ultralytics import YOLO

    dcfg = cfg["detection"]
    if dcfg.get("arch"):
        return YOLO(dcfg["arch"]).load(dcfg["model"])
    return YOLO(dcfg["model"])


def det_dataset_dir(cfg, letter: str) -> Path:
    return Path(cfg["paths"]["datasets"]) / "detection" / group_name(letter)


def det_data_yaml(cfg, letter: str) -> Path:
    return det_dataset_dir(cfg, letter) / "data.yaml"


def det_weights(cfg, letter: str, stage: str) -> Path:
    return Path(cfg["paths"]["models"]) / "detection" / stage / f"{group_name(letter)}.pt"


def abc_params_path(cfg, letter: str) -> Path:
    return Path(cfg["paths"]["models"]) / "abc" / f"{group_name(letter)}_best_params.json"


# ----------------------------------------------------------------------------- dataset
def build_detection_datasets(cfg: dict, groups=None) -> dict:
    """ROI crop -> CLAHE -> flips + 90 degree rotations -> overlapping tiles -> YOLO labels.

    Negative (lesion-free) tiles are sub-sampled per split to ``negative_ratio`` x positives
    to avoid the class imbalance described in the report.
    """
    groups = groups or detection_groups(cfg)
    roi_dir = Path(cfg["paths"]["processed"]) / "roi"
    meta = load_json(roi_dir / "metadata.json")
    classes = meta["classes"]
    splits = load_splits(cfg)
    tcfg = cfg["detection"]["tile"]
    aug = cfg["augment"]
    rng = random.Random(cfg.get("seed", 42))
    summary = {}

    for letter in groups:
        # images whose annotations are unknown would become false "lesion-free" samples
        recs = [r for r in meta["images"] if r.get("annotated", True)
                and (letter == POOLED or r["density"] == letter)]
        out = det_dataset_dir(cfg, letter)
        if out.exists():
            shutil.rmtree(out)

        # pass 1: geometry only - decide which tiles to write
        plan = defaultdict(list)  # split -> [(rec, (hflip, angle), tile, boxes, classes)]
        negatives = defaultdict(list)
        for rec in recs:
            split = splits[rec["id"]]
            boxes = np.array([l["box"] for l in rec["lesions"]], np.float32).reshape(-1, 4)
            cls = np.array([l["cls"] for l in rec["lesions"]], np.int64)
            for view in augment_views(aug, split):
                flip, a = view
                rb = view_boxes(boxes, rec["width"], rec["height"], flip, a)
                w, h = (rec["height"], rec["width"]) if a in (90, 270) else (rec["width"], rec["height"])
                for tile in make_tiles(w, h, tcfg["size"], tcfg["overlap"]):
                    tb, tc = boxes_in_tile(rb, cls, tile, tcfg["min_visibility"])
                    item = (rec, view, tile, tb, tc)
                    (plan[split] if len(tb) else negatives[split]).append(item)
        for split in SPLITS:
            n_neg = min(len(negatives[split]), int(round(tcfg["negative_ratio"] * len(plan[split]))))
            plan[split] += rng.sample(negatives[split], n_neg)

        # pass 2: write tiles, loading every source image once
        stats = {s: Counter() for s in SPLITS}
        by_image = defaultdict(list)
        for split, items in plan.items():
            for rec, view, tile, tb, tc in items:
                by_image[rec["id"]].append((split, rec, view, tile, tb, tc))
        for fid, items in tqdm(by_image.items(), desc=f"detection dataset {group_label(letter)}"):
            base = clahe_from_cfg(imread_gray(roi_dir / items[0][1]["image"]), cfg, "detection")
            views = {}
            for split, rec, view, (x1, y1, x2, y2), tb, tc in items:
                if view not in views:
                    views[view] = view_image(base, *view)
                name = f"{fid}_{view_suffix(*view)}_x{x1}_y{y1}"
                imwrite(out / "images" / split / f"{name}.png", views[view][y1:y2, x1:x2])
                label = out / "labels" / split / f"{name}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("\n".join(to_yolo_lines(tb, tc, x2 - x1, y2 - y1)), encoding="utf-8")
                stats[split]["tiles"] += 1
                stats[split]["positive_tiles" if len(tb) else "negative_tiles"] += 1
                for c in tc:
                    stats[split][f"boxes_{classes[int(c)]}"] += 1

        for split in SPLITS:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        data = {
            "path": str(out),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {i: n for i, n in enumerate(classes)},
        }
        with open(det_data_yaml(cfg, letter), "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
        summary[letter] = {s: dict(stats[s]) for s in SPLITS}
        print(f"{group_label(letter)}: {len(recs)} images, "
              + ", ".join(f"{s} {stats[s]['tiles']} tiles" for s in SPLITS))

    save_json(Path(cfg["paths"]["datasets"]) / "detection" / "summary.json", summary)
    return summary


# ----------------------------------------------------------------------------- training
def train_args(cfg: dict, params: dict | None = None, overrides: dict | None = None) -> dict:
    args = dict(cfg["detection"]["train"])
    args.update(params or {})
    args.update(overrides or {})
    args.setdefault("seed", cfg.get("seed", 42))
    args.setdefault("device", resolve_device(cfg))
    return args


def train_detector(cfg: dict, letter: str, stage: str = "base", params: dict | None = None) -> Path:
    if stage == "abc" and params is None:
        p = abc_params_path(cfg, letter)
        if not p.exists():
            raise FileNotFoundError(f"{p} not found - run `python main.py abc --density {letter}` first")
        params = load_json(p)["best_params"]
    model = build_yolo(cfg)
    model.train(
        data=str(det_data_yaml(cfg, letter)),
        project=str(Path(cfg["paths"]["runs"]) / "detection"),
        name=f"{group_name(letter)}_{stage}",
        exist_ok=True,
        **train_args(cfg, params),
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    dst = det_weights(cfg, letter, stage)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    print(f"{group_label(letter)} ({stage}) -> {dst}")
    return dst


# ----------------------------------------------------------------------------- evaluation
def metrics_rows(metrics, names: dict) -> list[dict]:
    """Overall + per-class rows (P, R, F1, mAP50, mAP50-95) from an ultralytics DetMetrics."""
    box = metrics.box
    rows = [{"class": "overall", "precision": float(box.mp), "recall": float(box.mr),
             "f1": f1(float(box.mp), float(box.mr)), "map50": float(box.map50), "map50_95": float(box.map)}]
    for i, c in enumerate(metrics.ap_class_index):
        p, r = float(box.p[i]), float(box.r[i])
        rows.append({"class": names[int(c)], "precision": p, "recall": r, "f1": f1(p, r),
                     "map50": float(box.ap50[i]), "map50_95": float(box.ap[i])})
    return rows


def evaluate_detectors(cfg: dict, groups=None, stages=STAGES, split: str = "test") -> list[dict]:
    from ultralytics import YOLO

    groups = groups or detection_groups(cfg)
    tcfg = cfg["detection"]["train"]
    all_rows, md = [], [f"# Detection results ({split} split, tile level)", ""]
    for letter in groups:
        md += [f"## {group_label(letter).capitalize()}", ""]
        for stage in stages:
            w = det_weights(cfg, letter, stage)
            if not w.exists():
                print(f"[skip] {w} not found")
                continue
            model = YOLO(str(w))
            m = model.val(data=str(det_data_yaml(cfg, letter)), split=split, imgsz=tcfg["imgsz"],
                          batch=max(1, int(tcfg["batch"])), device=resolve_device(cfg), plots=False,
                          project=str(Path(cfg["paths"]["runs"]) / "eval"), name=f"{group_name(letter)}_{stage}",
                          exist_ok=True, verbose=False)
            rows = metrics_rows(m, model.names)
            for r in rows:
                r.update(group=letter, stage=stage)
            all_rows += rows
            md += [f"**{'ABC optimizasyonundan sonra' if stage == 'abc' else 'Temel model'}**", "",
                   markdown_table(["", "Precision", "Recall", "F1", "mAP@50", "mAP@50-95"],
                                  [[r["class"], r["precision"], r["recall"], r["f1"], r["map50"], r["map50_95"]]
                                   for r in rows]), ""]
    out = Path(cfg["paths"]["results"])
    save_json(out / f"detection_metrics_{split}.json", all_rows)
    (out / f"detection_metrics_{split}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return all_rows
