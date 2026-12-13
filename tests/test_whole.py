import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mammo.evaluation import route_predictions  # noqa: E402
from mammo.whole import scaled_view, whole_class_ids  # noqa: E402

MASS, CALC = 0, 1


def _pred(boxes, scores, classes):
    return (np.array(boxes, np.float32).reshape(-1, 4), np.array(scores, np.float32), np.array(classes, int))


@pytest.mark.parametrize("hflip", [False, True])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_scaled_view_boxes_follow_pixels(hflip, angle):
    h, w = 3000, 1800
    img = np.zeros((h, w), np.uint8)
    box = np.array([[400, 1200, 800, 1700]], np.float32)  # a "mass" at full resolution
    img[1200:1700, 400:800] = 255
    out, b = scaled_view(img, box, 1024, hflip, angle)
    assert max(out.shape) == 1024
    x1, y1, x2, y2 = b[0]
    ys, xs = np.nonzero(out > 127)
    assert abs(xs.min() - x1) <= 1.5 and abs(xs.max() + 1 - x2) <= 1.5
    assert abs(ys.min() - y1) <= 1.5 and abs(ys.max() + 1 - y2) <= 1.5


def test_whole_class_ids():
    cfg = {"whole": {"classes": ["mass"]}}
    assert whole_class_ids(cfg, ["mass", "calcification"]) == [MASS]
    with pytest.raises(ValueError):
        whole_class_ids({"whole": {"classes": ["tumour"]}}, ["mass", "calcification"])


def test_route_masses_from_whole_calcifications_from_tiles():
    tiles = _pred([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.8], [MASS, CALC])
    whole = _pred([[100, 100, 300, 300], [5, 5, 8, 8]], [0.7, 0.6], [MASS, CALC])  # whole's calc is ignored
    b, s, c = route_predictions(tiles, whole, [MASS])
    got = sorted(zip(c.tolist(), s.astype(float).round(2).tolist()))
    assert got == [(MASS, 0.7), (CALC, 0.8)]


def test_route_combine_keeps_both_and_merges_duplicates():
    tiles = _pred([[100, 100, 300, 300], [500, 500, 600, 600]], [0.5, 0.4], [MASS, MASS])
    whole = _pred([[102, 98, 298, 305]], [0.7], [MASS])  # duplicate of the first tile mass
    b, s, c = route_predictions(tiles, whole, [MASS], combine=True, iou=0.5)
    assert sorted(s.astype(float).round(2).tolist()) == [0.4, 0.7]


def test_route_handles_missing_sources():
    whole = _pred([[1, 1, 5, 5]], [0.5], [MASS])
    b, s, c = route_predictions(None, whole, [MASS])
    assert c.tolist() == [MASS]
    b, s, c = route_predictions(None, None, [MASS])
    assert len(b) == 0 and b.shape == (0, 4)


def test_pretrain_dataset_external_train_inbreast_val(tmp_path):
    import json

    import cv2

    from mammo.whole import build_pretrain_dataset, whole_data_yaml

    classes = ["mass", "calcification"]
    roi = tmp_path / "processed" / "roi"
    ext = tmp_path / "external" / "cbis"
    for d in (roi / "images", ext / "images"):
        d.mkdir(parents=True)
    img = np.zeros((400, 300), np.uint8)
    img[50:350, 0:250] = 100
    for p in (roi / "images" / "a.png", roi / "images" / "b.png", ext / "images" / "c.png"):
        cv2.imwrite(str(p), img)
    rec = lambda i, les: {"id": i, "image": f"images/{i}.png", "width": 300, "height": 400,  # noqa: E731
                          "annotated": True, "lesions": les, "ignore": []}
    (roi / "metadata.json").write_text(json.dumps({"classes": classes, "images": [
        rec("a", [{"cls": 0, "box": [10, 10, 60, 60]}]), rec("b", [])]}))
    (tmp_path / "processed" / "splits.json").write_text(json.dumps({"a": "val", "b": "train"}))
    (ext / "metadata.json").write_text(json.dumps({"classes": classes, "images": [
        rec("c", [{"cls": 0, "box": [100, 100, 200, 200]}, {"cls": 1, "box": [20, 20, 40, 40]}])]}))
    cfg = {"paths": {"processed": str(tmp_path / "processed"), "datasets": str(tmp_path / "ds"),
                     "external": str(tmp_path / "external")},
           "augment": {"rotations": [0, 90], "hflip": True, "splits": ["train"]},
           "whole": {"classes": ["mass", "calcification"], "max_side": 200}}
    summary = build_pretrain_dataset(cfg, ["cbis", "vindr"])  # vindr missing -> skipped
    assert summary["train"]["images"] == 1  # external, one view only; INbreast train image excluded
    assert summary["val"]["images"] == 1 and summary["test"].get("images", 0) == 0
    assert summary["train"]["boxes_mass"] == 1 and summary["train"]["boxes_calcification"] == 1
    assert whole_data_yaml(cfg, "whole_pretrain").exists()
