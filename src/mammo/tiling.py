"""Section 2.1.3 - tiling (patch splitting) with overlap, for training and inference."""

from __future__ import annotations

import numpy as np

from .preprocess import clip_and_filter


def tile_starts(length: int, size: int, overlap: float) -> list[int]:
    """Start offsets covering ``[0, length)`` with windows of ``size`` and the given overlap.

    The last window is aligned to the image border so no pixels are lost and no padding is needed.
    """
    if length <= size:
        return [0]
    stride = max(1, int(round(size * (1.0 - overlap))))
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def make_tiles(width: int, height: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    return [
        (x, y, min(x + size, width), min(y + size, height))
        for y in tile_starts(height, size, overlap)
        for x in tile_starts(width, size, overlap)
    ]


def boxes_in_tile(boxes: np.ndarray, classes: np.ndarray, tile, min_visibility: float):
    """Boxes (tile coordinates) and their classes that are sufficiently visible in ``tile``."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    classes = np.asarray(classes, np.int64).reshape(-1)
    shifted, keep = clip_and_filter(boxes, tile, min_visibility=min_visibility, min_side=2.0)
    return shifted, classes[keep]


def to_yolo_lines(boxes: np.ndarray, classes: np.ndarray, width: int, height: int) -> list[str]:
    lines = []
    for (x1, y1, x2, y2), c in zip(boxes, classes):
        xc, yc = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{int(c)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines
