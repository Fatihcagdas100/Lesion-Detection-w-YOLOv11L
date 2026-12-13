"""Section 2.1.2 - breast ROI extraction with Faster R-CNN.

Workflow:
  1. ``roi-label``  : label ~100 breast boxes (interactive OpenCV tool, or Otsu bootstrap + review)
  2. ``roi-train``  : fine-tune a COCO pre-trained Faster R-CNN (2 classes: background, breast)
  3. ``roi-crop``   : crop every mammogram to the predicted breast box and shift lesion boxes
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from .config import torch_device
from .io_utils import imread_gray, imwrite, load_json, save_json
from .preprocess import breast_bbox_otsu, clip_and_filter, expand_box, iou_xyxy, resize_max_side


# ----------------------------------------------------------------------------- paths
def _labels_path(cfg) -> Path:
    return Path(cfg["paths"]["roi_labels"]) / "roi_labels.json"


def _weights_path(cfg) -> Path:
    return Path(cfg["paths"]["models"]) / "roi" / "roi_fasterrcnn.pt"


def _load_meta(cfg) -> dict:
    return load_json(Path(cfg["paths"]["interim"]) / "metadata.json")


def _load_labels(cfg) -> dict:
    p = _labels_path(cfg)
    return load_json(p) if p.exists() else {"images": {}}


# ----------------------------------------------------------------------------- labelling
def label_roi(cfg: dict, mode: str = "interactive", n: int | None = None) -> Path:
    """Create breast bounding-box labels for ``n`` images.

    * ``interactive``: draw the box with the mouse (ENTER/SPACE = accept, c = skip).
      The Otsu proposal is shown in green as a guide. Every label is saved immediately, so the
      session can be stopped with Ctrl+C and resumed later.
    * ``auto``: Otsu breast mask bounding box; previews are written for manual checking.
      Wrong ones can be fixed later with ``--mode interactive --relabel <ids>``.
    """
    meta = _load_meta(cfg)
    interim = Path(cfg["paths"]["interim"])
    n = n or cfg["roi"]["num_label_images"]
    labels = _load_labels(cfg)
    done = labels["images"]

    records = list(meta["images"])
    random.Random(cfg.get("seed", 42)).shuffle(records)
    todo = [r for r in records if r["id"] not in done][: max(0, n - len(done))]
    print(f"{len(done)} labelled, labelling {len(todo)} more (target {n})")

    preview_dir = Path(cfg["paths"]["roi_labels"]) / "previews"
    for rec in todo:
        img = imread_gray(interim / rec["image"])
        h, w = img.shape
        proposal = breast_bbox_otsu(img)
        if mode == "auto":
            box = proposal
            vis, _ = resize_max_side(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 800)
            s = vis.shape[0] / h
            cv2.rectangle(vis, (int(box[0] * s), int(box[1] * s)), (int(box[2] * s), int(box[3] * s)), (0, 0, 255), 3)
            imwrite(preview_dir / f"{rec['id']}.jpg", vis)
        else:
            box = _interactive_box(img, proposal, rec["id"])
            if box is None:
                continue
        done[rec["id"]] = [int(v) for v in box]
        save_json(_labels_path(cfg), labels)

    if mode != "auto":
        cv2.destroyAllWindows()
    print(f"saved {len(done)} labels -> {_labels_path(cfg)}")
    if mode == "auto":
        print(f"check previews in {preview_dir}")
    return _labels_path(cfg)


def relabel_roi(cfg: dict, ids: list[str]) -> None:
    meta = {r["id"]: r for r in _load_meta(cfg)["images"]}
    labels = _load_labels(cfg)
    interim = Path(cfg["paths"]["interim"])
    for fid in ids:
        img = imread_gray(interim / meta[fid]["image"])
        box = _interactive_box(img, labels["images"].get(fid) or breast_bbox_otsu(img), fid)
        if box is not None:
            labels["images"][fid] = [int(v) for v in box]
            save_json(_labels_path(cfg), labels)
    cv2.destroyAllWindows()


def _interactive_box(img: np.ndarray, proposal, title: str):
    h, w = img.shape
    vis, s = resize_max_side(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 900)
    p = [int(v * s) for v in proposal]
    cv2.rectangle(vis, (p[0], p[1]), (p[2], p[3]), (0, 200, 0), 1)
    win = f"ROI {title}  [draw box, ENTER/SPACE=accept, c=skip, Ctrl+C in terminal=quit]"
    x, y, bw, bh = cv2.selectROI(win, vis, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(win)
    if bw == 0 or bh == 0:
        print(f"  {title}: skipped")
        return None
    return (
        max(0, int(x / s)),
        max(0, int(y / s)),
        min(w, int(np.ceil((x + bw) / s))),
        min(h, int(np.ceil((y + bh) / s))),
    )


# ----------------------------------------------------------------------------- model
def build_model(arch: str, pretrained: bool = True, num_classes: int = 2):
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    builders = {
        "fasterrcnn_resnet50_fpn": torchvision.models.detection.fasterrcnn_resnet50_fpn,
        "fasterrcnn_resnet50_fpn_v2": torchvision.models.detection.fasterrcnn_resnet50_fpn_v2,
        "fasterrcnn_mobilenet_v3_large_fpn": torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn,
    }
    if arch not in builders:
        raise ValueError(f"Unknown ROI architecture {arch}; choose one of {list(builders)}")
    model = builders[arch](weights="DEFAULT" if pretrained else None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(img).float().div_(255.0)
    return t.unsqueeze(0).repeat(3, 1, 1)


class RoiDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[tuple[Path, list[int]]], max_side: int, train: bool):
        self.items, self.max_side, self.train = items, max_side, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, box = self.items[idx]
        img, s = resize_max_side(imread_gray(path), self.max_side)
        box = np.asarray(box, np.float32) * s
        if self.train and random.random() < 0.5:
            w = img.shape[1]
            img = np.ascontiguousarray(img[:, ::-1])
            box = np.array([w - box[2], box[1], w - box[0], box[3]], np.float32)
        target = {
            "boxes": torch.from_numpy(box).view(1, 4),
            "labels": torch.ones(1, dtype=torch.int64),
        }
        return _to_tensor(img), target, s


def _collate(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def predict_box(model, img: np.ndarray, max_side: int, device, score_thresh: float = 0.5):
    """Highest scoring breast box in original image coordinates, or ``None``."""
    small, s = resize_max_side(img, max_side)
    out = model([_to_tensor(small).to(device)])[0]
    keep = out["scores"] >= score_thresh
    if not bool(keep.any()):
        return None, 0.0
    i = int(out["scores"][keep].argmax())
    box = (out["boxes"][keep][i].cpu().numpy() / s).tolist()
    return box, float(out["scores"][keep][i])


def train_roi(cfg: dict) -> Path:
    rcfg = cfg["roi"]
    labels = _load_labels(cfg)["images"]
    if len(labels) < 5:
        raise RuntimeError("Too few ROI labels - run `python main.py roi-label` first")
    meta = {r["id"]: r for r in _load_meta(cfg)["images"]}
    interim = Path(cfg["paths"]["interim"])
    items = [(interim / meta[fid]["image"], box) for fid, box in sorted(labels.items()) if fid in meta]
    random.Random(cfg.get("seed", 42)).shuffle(items)
    n_val = max(1, int(round(len(items) * rcfg["val_fraction"])))
    val_items, train_items = items[:n_val], items[n_val:]
    print(f"ROI train {len(train_items)} / val {len(val_items)}")

    device = torch_device(cfg)
    torch.manual_seed(cfg.get("seed", 42))
    model = build_model(rcfg["arch"], rcfg.get("pretrained", True)).to(device)
    loader = torch.utils.data.DataLoader(
        RoiDataset(train_items, rcfg["max_side"], train=True),
        batch_size=rcfg["batch"], shuffle=True, num_workers=0, collate_fn=_collate,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=rcfg["lr"], momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rcfg["epochs"])

    out = _weights_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(rcfg["epochs"]):
        model.train()
        total = 0.0
        for imgs, targets, _ in tqdm(loader, desc=f"epoch {epoch + 1}/{rcfg['epochs']}", leave=False):
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        m = evaluate_roi_model(model, val_items, rcfg, device)
        print(
            f"epoch {epoch + 1:3d} loss {total / max(1, len(loader)):.4f} | "
            f"val precision@0.5 {m['precision']:.3f} recall@0.5 {m['recall']:.3f} mIoU {m['mean_iou']:.3f}"
        )
        score = m["mean_iou"] + m["precision"]
        if score > best:
            best = score
            torch.save({"arch": rcfg["arch"], "max_side": rcfg["max_side"], "state_dict": model.state_dict(),
                        "val_metrics": m, "epoch": epoch + 1}, out)
    print(f"best ROI model -> {out}")
    return out


@torch.no_grad()
def evaluate_roi_model(model, items, rcfg, device) -> dict:
    model.eval()
    tp = fp = fn = 0
    ious = []
    for path, gt in items:
        box, _ = predict_box(model, imread_gray(path), rcfg["max_side"], device, rcfg["score_thresh"])
        if box is None:
            fn += 1
            ious.append(0.0)
            continue
        iou = iou_xyxy(box, gt)
        ious.append(iou)
        if iou >= 0.5:
            tp += 1
        else:
            fp += 1
            fn += 1
    return {
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def load_roi_model(cfg: dict, device=None):
    """Faster R-CNN breast detector, or ``(None, None)`` for Otsu (``roi.method: otsu`` or no weights)."""
    if cfg["roi"].get("method", "model") == "otsu":
        return None, None
    path = _weights_path(cfg)
    if not path.exists():
        return None, None
    device = device or torch_device(cfg)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt.get("max_side", cfg["roi"]["max_side"])


def find_roi(cfg: dict, img: np.ndarray, model=None, max_side=None, device=None):
    """Breast crop box (int xyxy, with margin) using the ROI model, Otsu as fallback."""
    h, w = img.shape
    box, source = None, "otsu"
    if model is not None:
        box, _ = predict_box(model, img, max_side, device, cfg["roi"]["score_thresh"])
        source = "model" if box is not None else "otsu"
    if box is None:
        box = breast_bbox_otsu(img)
    return expand_box(box, cfg["roi"]["margin"], w, h), source


# ----------------------------------------------------------------------------- cropping
def crop_all(cfg: dict) -> Path:
    meta = _load_meta(cfg)
    interim = Path(cfg["paths"]["interim"])
    out_dir = Path(cfg["paths"]["processed"]) / "roi"
    device = torch_device(cfg)
    model, max_side = load_roi_model(cfg, device)
    if model is None and cfg["roi"].get("method", "model") != "otsu":
        print(f"[warn] {_weights_path(cfg)} not found - falling back to Otsu breast boxes")

    records, lost, expanded, sources = [], 0, 0, {"model": 0, "otsu": 0}
    for rec in tqdm(meta["images"], desc="ROI crop"):
        img = imread_gray(interim / rec["image"])
        crop, source = find_roi(cfg, img, model, max_side, device)
        sources[source] += 1
        boxes = np.array([l["box"] for l in rec["lesions"]], np.float32).reshape(-1, 4)
        if cfg["roi"].get("include_lesions", True) and len(boxes):
            # never cut annotated lesions out of the training data because of an imperfect ROI box
            grown = (
                min(crop[0], int(np.floor(boxes[:, 0].min()))),
                min(crop[1], int(np.floor(boxes[:, 1].min()))),
                max(crop[2], int(np.ceil(boxes[:, 2].max()))),
                max(crop[3], int(np.ceil(boxes[:, 3].max()))),
            )
            expanded += int(grown != tuple(crop))
            crop = grown
        x1, y1, x2, y2 = crop
        imwrite(out_dir / "images" / f"{rec['id']}.png", img[y1:y2, x1:x2])

        shifted, keep = clip_and_filter(boxes, crop, cfg["roi"]["min_lesion_visibility"], min_side=1.0)
        lost += int((~keep).sum())
        kept = [l for l, k in zip(rec["lesions"], keep) if k]
        ign = rec.get("ignore", [])
        ign_boxes, ign_keep = clip_and_filter(np.array([l["box"] for l in ign], np.float32).reshape(-1, 4),
                                              crop, 0.01, min_side=1.0)
        new = dict(rec)
        new.update(
            image=f"images/{rec['id']}.png",
            crop=[int(v) for v in crop],
            width=x2 - x1,
            height=y2 - y1,
            lesions=[{**l, "box": [float(v) for v in b]} for l, b in zip(kept, shifted)],
            ignore=[{**l, "box": [float(v) for v in b]}
                    for l, b in zip([l for l, k in zip(ign, ign_keep) if k], ign_boxes)],
        )
        records.append(new)

    save_json(out_dir / "metadata.json", {"classes": meta["classes"], "images": records})
    print(f"crop source: {sources}; crops expanded to keep lesions: {expanded}; lesions lost: {lost}")
    return out_dir / "metadata.json"
