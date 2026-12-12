"""End-to-end inference: ROI -> density classification -> tiled detection (pooled or per density)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from .config import resolve_device, torch_device
from .density import density_weights, prepare_density_image
from .detection import det_weights, group_for_density, group_label
from .io_utils import imread_gray, imwrite, save_json, to_bgr
from .preprocess import clahe_from_cfg
from .roi import find_roi, load_roi_model
from .tiling import make_tiles

COLORS = {0: (0, 0, 255), 1: (0, 220, 255)}  # BGR: mass red, calcification yellow


class MammoPipeline:
    def __init__(self, cfg: dict, stage: str | None = None):
        from ultralytics import YOLO

        self.cfg = cfg
        self.device = resolve_device(cfg)
        self.tdevice = torch_device(cfg)
        self.roi_model, self.roi_max_side = load_roi_model(cfg, self.tdevice)
        if self.roi_model is None and cfg["roi"].get("method", "model") != "otsu":
            print("[warn] ROI model not found - using Otsu breast boxes")
        dw = density_weights(cfg)
        if not dw.exists():
            raise FileNotFoundError(f"{dw} not found - train the density classifier first")
        self.density_model = YOLO(str(dw))
        self.stage = stage or cfg["inference"].get("stage", "auto")
        self._detectors: dict[str, object] = {}

    def _detector(self, density: str):
        from ultralytics import YOLO

        letter = group_for_density(self.cfg, density)
        if letter not in self._detectors:
            order = ["abc", "base"] if self.stage == "auto" else [self.stage]
            for stage in order:
                w = det_weights(self.cfg, letter, stage)
                if w.exists():
                    self._detectors[letter] = (YOLO(str(w)), stage)
                    break
            else:
                raise FileNotFoundError(f"no detector weights for {group_label(letter)} ({order})")
        return self._detectors[letter]

    def classify_density(self, crop: np.ndarray) -> tuple[str, dict]:
        img = to_bgr(prepare_density_image(crop, self.cfg))
        r = self.density_model.predict(img, imgsz=self.cfg["density"]["train"]["imgsz"],
                                       device=self.device, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()
        names = self.density_model.names
        return names[int(probs.argmax())], {names[i]: float(p) for i, p in enumerate(probs)}

    def detect_tiled(self, model, img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tcfg, icfg = self.cfg["detection"]["tile"], self.cfg["inference"]
        h, w = img.shape[:2]
        tiles = make_tiles(w, h, tcfg["size"], tcfg["overlap"])
        boxes, scores, classes = [], [], []
        for i in range(0, len(tiles), 8):
            chunk = tiles[i : i + 8]
            crops = [to_bgr(img[y1:y2, x1:x2]) for x1, y1, x2, y2 in chunk]
            results = model.predict(crops, imgsz=self.cfg["detection"]["train"]["imgsz"], conf=icfg["conf"],
                                    iou=icfg["iou"], device=self.device, verbose=False)
            for (x1, y1, _, _), r in zip(chunk, results):
                if len(r.boxes) == 0:
                    continue
                b = r.boxes.xyxy.cpu().numpy() + np.array([x1, y1, x1, y1], np.float32)
                boxes.append(b)
                scores.append(r.boxes.conf.cpu().numpy())
                classes.append(r.boxes.cls.cpu().numpy().astype(int))
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        b = torch.from_numpy(np.concatenate(boxes)).float()
        s = torch.from_numpy(np.concatenate(scores)).float()
        c = torch.from_numpy(np.concatenate(classes))
        keep = torchvision.ops.batched_nms(b, s, c, icfg["iou"]).numpy()  # merge overlapping tiles
        return b.numpy()[keep], s.numpy()[keep], c.numpy()[keep]

    def __call__(self, image: str | Path | np.ndarray) -> dict:
        img = imread_gray(image) if not isinstance(image, np.ndarray) else image
        (x1, y1, x2, y2), roi_source = find_roi(self.cfg, img, self.roi_model, self.roi_max_side, self.tdevice)
        crop = img[y1:y2, x1:x2]
        letter, probs = self.classify_density(crop)
        model, stage = self._detector(letter)
        boxes, scores, classes = self.detect_tiled(model, clahe_from_cfg(crop, self.cfg, "detection"))
        boxes = boxes + np.array([x1, y1, x1, y1], np.float32)
        return {
            "roi": [int(x1), int(y1), int(x2), int(y2)],
            "roi_source": roi_source,
            "density": letter,
            "density_probs": probs,
            "detector_stage": stage,
            "detections": [
                {"class": model.names[int(c)], "class_id": int(c), "score": float(s),
                 "box": [round(float(v), 1) for v in b]}
                for b, s, c in zip(boxes, scores, classes)
            ],
        }


def draw(img: np.ndarray, result: dict) -> np.ndarray:
    vis = to_bgr(img).copy()
    t = max(2, int(max(vis.shape[:2]) / 800))
    x1, y1, x2, y2 = result["roi"]
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), t)
    for d in result["detections"]:
        b = [int(v) for v in d["box"]]
        color = COLORS.get(d["class_id"], (255, 0, 255))
        cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), color, t)
        cv2.putText(vis, f"{d['class']} {d['score']:.2f}", (b[0], max(0, b[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, color, t)
    cv2.putText(vis, f"density {result['density']} ({result['density_probs'][result['density']]:.2f})",
                (x1 + 10, y1 + 40 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * t, (0, 200, 0), t)
    return vis


def predict(cfg: dict, source: str | Path, out_dir: str | Path | None = None, stage: str | None = None) -> list:
    source = Path(source)
    out_dir = Path(out_dir) if out_dir else Path(cfg["paths"]["results"]) / "predictions"
    exts = {".dcm", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    files = sorted(p for p in source.rglob("*") if p.suffix.lower() in exts) if source.is_dir() else [source]
    pipe = MammoPipeline(cfg, stage)
    outputs = []
    pct = tuple(cfg["inbreast"].get("intensity_percentiles", (0.5, 99.5)))
    for f in files:
        img = imread_gray(f, pct)
        res = pipe(img)
        res["file"] = str(f)
        imwrite(out_dir / f"{f.stem}.jpg", draw(img, res))
        outputs.append(res)
        print(f"{f.name}: density {res['density']}, {len(res['detections'])} detections")
    save_json(out_dir / "predictions.json", outputs)
    print(f"results -> {out_dir}")
    return outputs
