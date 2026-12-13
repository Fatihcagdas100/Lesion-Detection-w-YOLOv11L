"""Image pre-processing and box geometry (CLAHE, rotations, flips, crops, resizing)."""

from __future__ import annotations

import cv2
import numpy as np

_ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


# ----------------------------------------------------------------------------- filters
def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid=(8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(int(t) for t in tile_grid))
    return clahe.apply(img)


def clahe_from_cfg(img: np.ndarray, cfg: dict, task: str) -> np.ndarray:
    c = cfg.get("clahe", {})
    if c.get("enabled", False) and task in c.get("apply_to", []):
        return apply_clahe(img, c.get("clip_limit", 2.0), c.get("tile_grid", (8, 8)))
    return img


# ----------------------------------------------------------------------------- rotation
def rotate_image(img: np.ndarray, angle: int) -> np.ndarray:
    """Rotate clockwise by 0/90/180/270 degrees."""
    angle = int(angle) % 360
    if angle == 0:
        return img
    if angle not in _ROTATE_CODES:
        raise ValueError(f"Only multiples of 90 degrees are supported, got {angle}")
    return cv2.rotate(img, _ROTATE_CODES[angle])


def rotate_boxes(boxes: np.ndarray, width: int, height: int, angle: int) -> np.ndarray:
    """Rotate xyxy boxes (continuous pixel coordinates) clockwise with the image.

    ``width``/``height`` are the size of the image *before* rotation.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    angle = int(angle) % 360
    if angle == 0 or len(boxes) == 0:
        return boxes.copy()
    x1, y1, x2, y2 = boxes.T
    W, H = float(width), float(height)
    if angle == 90:  # (x, y) -> (H - y, x)
        out = np.stack([H - y2, x1, H - y1, x2], axis=1)
    elif angle == 180:  # (x, y) -> (W - x, H - y)
        out = np.stack([W - x2, H - y2, W - x1, H - y1], axis=1)
    elif angle == 270:  # (x, y) -> (y, W - x)
        out = np.stack([y1, W - x2, y2, W - x1], axis=1)
    else:
        raise ValueError(f"Only multiples of 90 degrees are supported, got {angle}")
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- flips / views
def flip_boxes(boxes: np.ndarray, width: int) -> np.ndarray:
    """Mirror xyxy boxes horizontally in an image of the given width."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    W = float(width)
    return np.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], axis=1).astype(np.float32)


def augment_views(aug: dict, split: str) -> list[tuple[bool, int]]:
    """Offline views ``(hflip, angle)`` for a split; only the original view outside ``aug['splits']``.

    Horizontal flip + the four 90 degree rotations give the 8 symmetries of the image.
    """
    if split not in aug.get("splits", []):
        return [(False, 0)]
    flips = [False, True] if aug.get("hflip", False) else [False]
    return [(f, int(a)) for f in flips for a in aug.get("rotations", [0])]


def view_image(img: np.ndarray, hflip: bool, angle: int) -> np.ndarray:
    """Apply a view: horizontal flip first, then clockwise rotation."""
    return rotate_image(cv2.flip(img, 1) if hflip else img, angle)


def view_boxes(boxes: np.ndarray, width: int, height: int, hflip: bool, angle: int) -> np.ndarray:
    """Boxes for :func:`view_image`; ``width``/``height`` are the original image size."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if hflip and len(boxes):
        boxes = flip_boxes(boxes, width)
    return rotate_boxes(boxes, width, height, angle)


def view_suffix(hflip: bool, angle: int) -> str:
    return f"r{int(angle)}" + ("f" if hflip else "")


# ----------------------------------------------------------------------------- boxes
def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def clip_and_filter(boxes: np.ndarray, region, min_visibility: float = 0.5, min_side: float = 2.0):
    """Shift boxes into ``region`` (x1, y1, x2, y2) coordinates and drop mostly hidden ones.

    Returns ``(shifted_boxes, keep_mask)`` where ``keep_mask`` refers to the input boxes.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes, np.zeros(0, dtype=bool)
    rx1, ry1, rx2, ry2 = [float(v) for v in region]
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], rx1, rx2)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], ry1, ry2)
    vis = box_area(clipped) / np.maximum(box_area(boxes), 1e-6)
    w = clipped[:, 2] - clipped[:, 0]
    h = clipped[:, 3] - clipped[:, 1]
    keep = (vis >= min_visibility) & (w >= min_side) & (h >= min_side)
    shifted = clipped[keep] - np.array([rx1, ry1, rx1, ry1], dtype=np.float32)
    return shifted, keep


def iou_xyxy(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area(a)[0] + box_area(b)[0] - inter
    return float(inter / union) if union > 0 else 0.0


def expand_box(box, margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box]
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return (
        int(max(0, np.floor(x1 - mx))),
        int(max(0, np.floor(y1 - my))),
        int(min(width, np.ceil(x2 + mx))),
        int(min(height, np.ceil(y2 + my))),
    )


# ----------------------------------------------------------------------------- breast mask
def breast_bbox_otsu(img: np.ndarray, max_threshold: int = 20) -> tuple[int, int, int, int]:
    """Bounding box of the largest non-background connected region (classic breast mask).

    If the image has a true black background (INbreast after :func:`normalize_to_uint8`), every
    non-zero pixel is foreground. Otherwise the threshold is ``min(Otsu, max_threshold)``: a low
    cap keeps Otsu from separating dense tissue / bright lesions from the rest of the breast.
    Used to bootstrap ROI labels and as a fallback when the ROI model finds nothing.
    """
    h, w = img.shape[:2]
    scale = 1024.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_NEAREST)
    if (small == 0).mean() > 0.05:
        mask = (small > 0).astype(np.uint8) * 255
    else:
        small = cv2.GaussianBlur(small, (5, 5), 0)
        otsu, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, mask = cv2.threshold(small, min(otsu, max_threshold), 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0, 0, w, h
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = stats[largest, :4]
    return (
        int(max(0, np.floor(x / scale))),
        int(max(0, np.floor(y / scale))),
        int(min(w, np.ceil((x + bw) / scale))),
        int(min(h, np.ceil((y + bh) / scale))),
    )


def breast_bbox_film(img: np.ndarray) -> tuple[int, int, int, int]:
    """Breast box on scanned film (CBIS-DDSM): the background is not exactly 0 and carries scanner
    noise, film edges and lead markers, so :func:`breast_bbox_otsu`'s "non-zero = breast" rule
    keeps the whole film. A low blurred threshold (half of Otsu, clipped to 15-40) plus an opening
    separates the breast from those; the largest component is the breast."""
    h, w = img.shape[:2]
    s = 512.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (9, 9), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blur > float(np.clip(otsu * 0.5, 15, 40))).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0, 0, w, h
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = stats[i, :4]
    return (int(max(0, np.floor(x / s))), int(max(0, np.floor(y / s))),
            int(min(w, np.ceil((x + bw) / s))), int(min(h, np.ceil((y + bh) / s))))


# ----------------------------------------------------------------------------- resizing
def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return img, scale


def pad_to_square(img: np.ndarray, value: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=value)
