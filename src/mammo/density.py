"""Section 2.2 - breast density (ACR A-D) classification with YOLO11L-cls."""

from __future__ import annotations

import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import DENSITY_LETTERS, resolve_device
from .io_utils import imread_gray, imwrite, load_json, save_json
from .metrics import classification_report, markdown_table
from .preprocess import augment_views, clahe_from_cfg, pad_to_square, resize_max_side, view_image, view_suffix
from .splits import SPLITS, load_splits


def density_dataset_dir(cfg) -> Path:
    return Path(cfg["paths"]["datasets"]) / "density"


def density_weights(cfg) -> Path:
    return Path(cfg["paths"]["models"]) / "density" / "best.pt"


def prepare_density_image(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Same transform at dataset-build and inference time (ROI crop already applied)."""
    dcfg = cfg["density"]
    img = clahe_from_cfg(img, cfg, "density")
    img, _ = resize_max_side(img, dcfg["save_max_side"])
    if dcfg.get("pad_to_square", True):
        img = pad_to_square(img)
    return img


def build_density_dataset(cfg: dict) -> Path:
    roi_dir = Path(cfg["paths"]["processed"]) / "roi"
    meta = load_json(roi_dir / "metadata.json")
    splits = load_splits(cfg)
    out = density_dataset_dir(cfg)
    if out.exists():
        shutil.rmtree(out)

    aug = cfg["augment"]
    counts = defaultdict(Counter)
    for rec in tqdm(meta["images"], desc="density dataset"):
        if rec["density"] is None:
            continue
        split = splits[rec["id"]]
        img = prepare_density_image(imread_gray(roi_dir / rec["image"]), cfg)
        for flip, a in augment_views(aug, split):
            name = f"{rec['id']}_{view_suffix(flip, a)}.png"
            imwrite(out / split / rec["density"] / name, view_image(img, flip, a))
            counts[rec["density"]][split] += 1

    # ultralytics expects every class folder to exist in every split
    for split in SPLITS:
        for letter in DENSITY_LETTERS:
            (out / split / letter).mkdir(parents=True, exist_ok=True)

    print(f"{'density':>8} " + " ".join(f"{s:>6}" for s in SPLITS) + "  total")
    for letter in DENSITY_LETTERS:
        c = counts[letter]
        print(f"{letter:>8} " + " ".join(f"{c[s]:>6}" for s in SPLITS) + f"  {sum(c.values()):>5}")
    return out


def train_density(cfg: dict) -> Path:
    from ultralytics import YOLO

    dcfg = cfg["density"]
    model = YOLO(dcfg["model"])
    model.train(
        data=str(density_dataset_dir(cfg)),
        project=str(Path(cfg["paths"]["runs"]) / "density"),
        name=Path(dcfg["model"]).stem,
        exist_ok=True,
        seed=cfg.get("seed", 42),
        device=resolve_device(cfg),
        **dcfg["train"],
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    dst = density_weights(cfg)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    print(f"density classifier -> {dst}")
    return dst


def evaluate_density(cfg: dict, split: str = "test", weights: str | Path | None = None) -> dict:
    from ultralytics import YOLO

    weights = Path(weights) if weights else density_weights(cfg)
    model = YOLO(str(weights))
    root = density_dataset_dir(cfg) / split
    files = sorted(root.glob("*/*.png"))
    if not files:
        raise FileNotFoundError(f"no images under {root}")

    y_true, y_pred = [], []
    for i in tqdm(range(0, len(files), 32), desc=f"density eval ({split})"):
        chunk = files[i : i + 32]
        results = model.predict([str(f) for f in chunk], imgsz=cfg["density"]["train"]["imgsz"],
                                device=resolve_device(cfg), verbose=False)
        for f, r in zip(chunk, results):
            y_true.append(f.parent.name)
            y_pred.append(model.names[int(r.probs.top1)])

    report = classification_report(y_true, y_pred, list(DENSITY_LETTERS))
    out_dir = Path(cfg["paths"]["results"])
    save_json(out_dir / f"density_metrics_{split}.json", report)

    rows = [[l, v["precision"], v["recall"], v["f1"], v["support"]] for l, v in report["per_class"].items()]
    md = [f"## Density classification ({split})", "",
          markdown_table(["Class", "Precision", "Recall", "F1", "N"], rows), "",
          f"Accuracy: {report['accuracy']:.3f} | Macro F1: {report['macro_f1']:.3f} | "
          f"Weighted F1: {report['weighted_f1']:.3f}", "",
          "Confusion matrix (rows = true, cols = predicted):", "",
          markdown_table(["", *DENSITY_LETTERS],
                         [[l, *row] for l, row in zip(DENSITY_LETTERS, report["confusion_matrix"]["matrix"])])]
    (out_dir / f"density_metrics_{split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return report
