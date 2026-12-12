import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mammo.preprocess import (  # noqa: E402
    augment_views,
    clip_and_filter,
    rotate_boxes,
    rotate_image,
    view_boxes,
    view_image,
    view_suffix,
)
from mammo.tiling import make_tiles, tile_starts, to_yolo_lines  # noqa: E402


def _mask_box(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rotate_boxes_matches_rotated_pixels(angle):
    h, w = 37, 61
    box = np.array([[5, 7, 20, 30]], np.float32)
    mask = np.zeros((h, w), np.uint8)
    x1, y1, x2, y2 = box[0].astype(int)
    mask[y1:y2, x1:x2] = 255
    expected = _mask_box(rotate_image(mask, angle))
    got = rotate_boxes(box, w, h, angle)[0]
    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("hflip", [False, True])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_view_boxes_match_viewed_pixels(hflip, angle):
    h, w = 37, 61
    box = np.array([[5, 7, 20, 30]], np.float32)
    mask = np.zeros((h, w), np.uint8)
    x1, y1, x2, y2 = box[0].astype(int)
    mask[y1:y2, x1:x2] = 255
    expected = _mask_box(view_image(mask, hflip, angle))
    got = view_boxes(box, w, h, hflip, angle)[0]
    np.testing.assert_allclose(got, expected)


def test_augment_views_per_split():
    aug = {"rotations": [0, 90, 180, 270], "hflip": True, "splits": ["train"]}
    views = augment_views(aug, "train")
    assert len(views) == 8 and len(set(views)) == 8
    assert augment_views(aug, "test") == [(False, 0)]
    assert len(augment_views({**aug, "hflip": False}, "train")) == 4
    assert len({view_suffix(*v) for v in views}) == 8


def test_tiles_cover_image_with_overlap():
    starts = tile_starts(3000, 1024, 0.2)
    assert starts[0] == 0 and starts[-1] == 3000 - 1024
    assert all(b - a <= 1024 for a, b in zip(starts, starts[1:]))
    tiles = make_tiles(500, 3000, 1024, 0.2)
    assert all(t[2] - t[0] == 500 for t in tiles)  # narrower than tile -> single column
    covered = np.zeros(3000, bool)
    for t in tiles:
        covered[t[1]:t[3]] = True
    assert covered.all()


def test_clip_and_filter_visibility():
    boxes = np.array([[0, 0, 10, 10], [90, 90, 110, 110], [200, 200, 210, 210]], np.float32)
    shifted, keep = clip_and_filter(boxes, (0, 0, 100, 100), min_visibility=0.3)
    assert keep.tolist() == [True, False, False]  # 2nd box only 25% visible
    shifted, keep = clip_and_filter(boxes, (50, 50, 150, 150), min_visibility=0.2)
    assert keep.tolist() == [False, True, False]
    np.testing.assert_allclose(shifted[0], [40, 40, 60, 60])


def test_yolo_lines_normalised():
    line = to_yolo_lines(np.array([[10, 20, 30, 60]], np.float32), np.array([1]), 100, 200)[0]
    c, xc, yc, bw, bh = line.split()
    assert c == "1"
    assert np.allclose([float(xc), float(yc), float(bw), float(bh)], [0.2, 0.2, 0.2, 0.2])
