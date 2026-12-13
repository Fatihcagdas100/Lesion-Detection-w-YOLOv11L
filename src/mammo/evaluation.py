"""Image-level detection evaluation: whole-breast tiled inference + FROC.

Tile-level metrics (``evaluate``) only look at lesion tiles plus a few sampled negatives, so
false positives over the rest of the breast are invisible. Here every annotated image of a split
is scanned tile by tile exactly as at inference time, detections are merged across tiles, and
results are reported as FROC: per class, lesion sensitivity versus false positives per image.

With a whole-breast detector (``whole.enabled``, see :mod:`mammo.whole`) the classes in
``whole.classes`` come from that model and the rest from the tiles (``whole.combine: true`` keeps
both sources for those classes and merges them with NMS).

Matching (per class, greedy is not needed because both sides use a *hit* rule):

* a ground-truth lesion is **detected** at a threshold if some prediction of that class hits it,
* a prediction is a **false positive** if it hits no ground-truth lesion of its class,

where "hit" means IoU >= ``eval.iou`` or the centre of the ground-truth box lies inside the
predicted box. The centre rule matters for calcifications: one predicted box often covers a
cluster of tiny annotated calcifications, which should all count as found, not as misses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import resolve_device
from .io_utils import imread_gray, load_json, save_json, to_bgr
from .metrics import markdown_table
from .preprocess import clahe_from_cfg
from .splits import load_splits
from .tiling import make_tiles

DEFAULT_FP_RATES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


# ----------------------------------------------------------------------------- inference
def tiled_predict(model, img: np.ndarray, cfg: dict, conf: float | None = None, iou: float | None = None,
                  batch: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a YOLO detector over overlapping tiles of a grey image; boxes in image coordinates."""
    import torch
    import torchvision

    tcfg, icfg = cfg["detection"]["tile"], cfg["inference"]
    conf = icfg["conf"] if conf is None else conf
    iou = icfg["iou"] if iou is None else iou
    h, w = img.shape[:2]
    tiles = make_tiles(w, h, tcfg["size"], tcfg["overlap"])
    boxes, scores, classes = [], [], []
    for i in range(0, len(tiles), batch):
        chunk = tiles[i : i + batch]
        crops = [to_bgr(img[y1:y2, x1:x2]) for x1, y1, x2, y2 in chunk]
        results = model.predict(crops, imgsz=cfg["detection"]["train"]["imgsz"], conf=conf, iou=iou,
                                device=resolve_device(cfg), verbose=False)
        for (x1, y1, _, _), r in zip(chunk, results):
            if len(r.boxes) == 0:
                continue
            boxes.append(r.boxes.xyxy.cpu().numpy() + np.array([x1, y1, x1, y1], np.float32))
            scores.append(r.boxes.conf.cpu().numpy())
            classes.append(r.boxes.cls.cpu().numpy().astype(int))
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    b = torch.from_numpy(np.concatenate(boxes)).float()
    s = torch.from_numpy(np.concatenate(scores)).float()
    c = torch.from_numpy(np.concatenate(classes))
    keep = torchvision.ops.batched_nms(b, s, c, iou).numpy()  # merge duplicates from overlapping tiles
    return b.numpy()[keep], s.numpy()[keep], c.numpy()[keep]


EMPTY = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))


def route_predictions(tiles, whole, whole_ids, combine: bool = False, iou: float = 0.5):
    """Merge tile and whole-breast predictions ``(boxes, scores, classes)`` per class.

    Classes in ``whole_ids`` are taken from ``whole`` (and dropped from ``tiles`` unless ``combine``);
    the rest come from ``tiles``. Either source may be ``None``.
    """
    import torch
    import torchvision

    whole_ids = np.asarray(list(whole_ids), int)
    parts = []
    if tiles is not None:
        b, s, c = tiles
        keep = np.ones(len(c), bool) if combine else ~np.isin(c, whole_ids)
        parts.append((b[keep], s[keep], c[keep]))
    if whole is not None:
        b, s, c = whole
        keep = np.isin(c, whole_ids)
        parts.append((b[keep], s[keep], c[keep]))
    parts = [p for p in parts if len(p[2])]
    if not parts:
        return EMPTY
    b = np.concatenate([p[0] for p in parts]).astype(np.float32)
    s = np.concatenate([p[1] for p in parts]).astype(np.float32)
    c = np.concatenate([p[2] for p in parts]).astype(int)
    if combine and tiles is not None and whole is not None:
        keep = torchvision.ops.batched_nms(torch.from_numpy(b), torch.from_numpy(s), torch.from_numpy(c), iou).numpy()
        b, s, c = b[keep], s[keep], c[keep]
    return b, s, c


def combined_predict(img: np.ndarray, cfg: dict, tile_model=None, whole_model=None, whole_ids=(),
                     conf: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-scale detection on a grey ROI crop: tiles (small lesions) + whole breast (``whole.classes``)."""
    from .whole import whole_cfg, whole_predict

    tiles = tiled_predict(tile_model, img, cfg, conf=conf) if tile_model is not None else None
    whole = whole_predict(whole_model, img, cfg, list(whole_ids), conf=conf) if whole_model is not None else None
    if whole is None:
        return tiles if tiles is not None else EMPTY
    return route_predictions(tiles, whole, whole_ids, bool(whole_cfg(cfg).get("combine", False)),
                             float(cfg["inference"]["iou"]))


# ----------------------------------------------------------------------------- matching / FROC
def hit_matrix(pred: np.ndarray, gt: np.ndarray, iou_thr: float) -> np.ndarray:
    """``(n_pred, n_gt)`` bool: IoU >= ``iou_thr`` or the GT centre lies inside the prediction."""
    pred = np.asarray(pred, np.float32).reshape(-1, 4)
    gt = np.asarray(gt, np.float32).reshape(-1, 4)
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), bool)
    px1, py1, px2, py2 = [pred[:, i : i + 1] for i in range(4)]
    gx1, gy1, gx2, gy2 = [gt[:, i][None] for i in range(4)]
    iw = np.clip(np.minimum(px2, gx2) - np.maximum(px1, gx1), 0, None)
    ih = np.clip(np.minimum(py2, gy2) - np.maximum(py1, gy1), 0, None)
    inter = iw * ih
    union = (px2 - px1) * (py2 - py1) + (gx2 - gx1) * (gy2 - gy1) - inter
    iou = inter / np.maximum(union, 1e-9)
    gcx, gcy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
    centre = (gcx >= px1) & (gcx <= px2) & (gcy >= py1) & (gcy <= py2)
    return (iou >= iou_thr) | centre


def centres_in(pred: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """``(n_pred,)`` bool: the centre of each prediction lies inside one of ``regions``."""
    pred = np.asarray(pred, np.float32).reshape(-1, 4)
    regions = np.asarray(regions, np.float32).reshape(-1, 4)
    if len(pred) == 0 or len(regions) == 0:
        return np.zeros(len(pred), bool)
    cx, cy = ((pred[:, 0] + pred[:, 2]) / 2)[:, None], ((pred[:, 1] + pred[:, 3]) / 2)[:, None]
    r = regions[None]
    return ((cx >= r[..., 0]) & (cx <= r[..., 2]) & (cy >= r[..., 1]) & (cy <= r[..., 3])).any(axis=1)


def image_events(scores: np.ndarray, hits: np.ndarray, ignored: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Per-image FROC events for one class.

    Returns ``(fp_scores, gt_scores)``: the scores of predictions that hit nothing (false positives;
    those flagged in ``ignored``, e.g. on an isolated calcification, are dropped instead) and, for
    every GT lesion, the highest score of a prediction that hits it (``-inf`` if none).
    A lesion is detected at threshold ``t`` iff its score >= t.
    """
    scores = np.asarray(scores, np.float32).reshape(-1)
    n_gt = hits.shape[1]
    miss = ~hits.any(axis=1)
    if ignored is not None:
        miss &= ~np.asarray(ignored, bool)
    fp_scores = scores[miss] if len(scores) else np.zeros(0, np.float32)
    gt_scores = np.full(n_gt, -np.inf, np.float32)
    for j in range(n_gt):
        if hits[:, j].any():
            gt_scores[j] = scores[hits[:, j]].max()
    return fp_scores, gt_scores


def froc_curve(fp_scores: np.ndarray, gt_scores: np.ndarray, n_images: int) -> dict:
    """FROC points over all thresholds: false positives per image and lesion sensitivity."""
    fp_asc = np.sort(np.asarray(fp_scores, np.float32))
    gt_scores = np.asarray(gt_scores, np.float32)
    gt_asc = np.sort(gt_scores[np.isfinite(gt_scores)])
    thr = np.unique(np.concatenate([fp_asc, gt_asc]))[::-1]  # descending
    n_gt = max(1, len(gt_scores))
    # count of scores >= t for every threshold at once
    fppi = (len(fp_asc) - np.searchsorted(fp_asc, thr, side="left")).astype(np.float64) / max(1, n_images)
    sens = (len(gt_asc) - np.searchsorted(gt_asc, thr, side="left")).astype(np.float64) / n_gt
    return {"thresholds": thr.tolist(), "fppi": fppi.tolist(), "sensitivity": sens.tolist(),
            "n_lesions": int(len(gt_scores)), "n_images": int(n_images)}


def sensitivity_at(curve: dict, rates=DEFAULT_FP_RATES) -> dict[float, float]:
    """Best sensitivity reachable without exceeding each false-positives-per-image rate."""
    fppi, sens = np.asarray(curve["fppi"]), np.asarray(curve["sensitivity"])
    out = {}
    for r in rates:
        ok = fppi <= r
        out[float(r)] = float(sens[ok].max()) if ok.any() else 0.0
    return out


# ----------------------------------------------------------------------------- main step
def evaluate_images(cfg: dict, weights: str | Path | None, split: str = "val", out_name: str | None = None,
                    whole_weights: str | Path | None = None) -> dict:
    """Whole-image FROC on the annotated images of ``split``.

    ``weights`` is the tile detector, ``whole_weights`` the optional whole-breast detector; at least
    one is required. Only classes some model predicts are reported.
    """
    from ultralytics import YOLO

    from .whole import whole_class_ids

    if weights is None and whole_weights is None:
        raise ValueError("no detector weights given")

    ecfg = cfg.get("eval", {})
    iou_thr = float(ecfg.get("iou", 0.3))
    rates = tuple(ecfg.get("fp_rates", DEFAULT_FP_RATES))
    roi_dir = Path(cfg["paths"]["processed"]) / "roi"
    meta = load_json(roi_dir / "metadata.json")
    classes = meta["classes"]
    splits = load_splits(cfg)
    recs = [r for r in meta["images"] if splits.get(r["id"]) == split and r.get("annotated", True)]
    if not recs:
        raise ValueError(f"no annotated images in split '{split}'")

    tile_model = YOLO(str(weights)) if weights is not None else None
    whole_model = YOLO(str(whole_weights)) if whole_weights is not None else None
    whole_ids = whole_class_ids(cfg, classes) if whole_model is not None else []
    reported = [c for c in range(len(classes)) if tile_model is not None or c in whole_ids]
    sources = {classes[c]: ("whole" if c in whole_ids else "tiles") for c in reported}
    if whole_model is not None and tile_model is not None and cfg["whole"].get("combine", False):
        sources.update({classes[c]: "tiles+whole" for c in whole_ids})
    fp = {c: [] for c in reported}
    gt = {c: [] for c in range(len(classes))}
    per_image = []
    for rec in tqdm(recs, desc=f"FROC {split}"):
        img = clahe_from_cfg(imread_gray(roi_dir / rec["image"]), cfg, "detection")
        boxes, scores, cls = combined_predict(img, cfg, tile_model, whole_model, whole_ids,
                                              conf=float(ecfg.get("min_conf", 0.01)))
        gboxes = np.array([l["box"] for l in rec["lesions"]], np.float32).reshape(-1, 4)
        gcls = np.array([l["cls"] for l in rec["lesions"]], np.int64)
        ign = rec.get("ignore", [])
        iboxes = np.array([l["box"] for l in ign], np.float32).reshape(-1, 4)
        icls = np.array([l["cls"] for l in ign], np.int64)
        for c in fp:
            pm, gm = cls == c, gcls == c
            hits = hit_matrix(boxes[pm], gboxes[gm], iou_thr)
            f, g = image_events(scores[pm], hits, centres_in(boxes[pm], iboxes[icls == c]))
            fp[c].append(f)
            gt[c].append(g)
        per_image.append({"id": rec["id"], "density": rec["density"], "n_pred": int(len(boxes)),
                          "n_gt": int(len(gboxes))})

    report = {"weights": None if weights is None else str(weights),
              "whole_weights": None if whole_weights is None else str(whole_weights),
              "sources": sources, "split": split, "iou": iou_thr, "n_images": len(recs), "classes": {}}
    rows = []
    for c in reported:
        name = classes[c]
        curve = froc_curve(np.concatenate(fp[c]), np.concatenate(gt[c]), len(recs))
        at = sensitivity_at(curve, rates)
        report["classes"][name] = {"sensitivity_at_fppi": at, "mean_sensitivity": float(np.mean(list(at.values()))),
                                   "curve": curve}
        rows.append([name, sources[name], curve["n_lesions"]] + [at[float(r)] for r in rates]
                    + [report["classes"][name]["mean_sensitivity"]])
    report["per_image"] = per_image

    out = Path(cfg["paths"]["results"])
    stem = out_name or f"froc_{split}"
    save_json(out / f"{stem}.json", report)
    md = [f"# Image-level FROC ({split}, {len(recs)} images)", "",
          f"Tile detector: `{weights}`  ", f"Whole-breast detector: `{whole_weights}`  ", f"Hit: IoU >= {iou_thr} or GT centre inside the prediction", "",
          "Sensitivity at false positives per image:", "",
          markdown_table(["class", "source", "lesions"] + [f"{r:g} FP/img" for r in rates] + ["mean"], rows)]
    (out / f"{stem}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return report
