import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mammo.evaluation import froc_curve, hit_matrix, image_events, sensitivity_at  # noqa: E402


def test_hit_by_iou_or_gt_centre():
    gt = np.array([[0, 0, 10, 10], [100, 100, 104, 104]], np.float32)
    pred = np.array([
        [1, 1, 11, 11],      # IoU ~0.68 with gt0
        [90, 90, 120, 120],  # big box around the tiny gt1: IoU small but contains its centre
        [50, 50, 60, 60],    # hits nothing
    ], np.float32)
    h = hit_matrix(pred, gt, iou_thr=0.3)
    assert h.tolist() == [[True, False], [False, True], [False, False]]


def test_cluster_box_detects_every_calcification_inside():
    gt = np.array([[10, 10, 12, 12], [20, 20, 22, 22], [80, 80, 82, 82]], np.float32)
    pred = np.array([[5, 5, 30, 30]], np.float32)
    fp, g = image_events(np.array([0.9]), hit_matrix(pred, gt, 0.3))
    assert len(fp) == 0
    assert g[:2].tolist() == [np.float32(0.9)] * 2 and np.isneginf(g[2])


def test_froc_counts():
    # image 1: one lesion found at 0.8, one FP at 0.6; image 2: one lesion missed, one FP at 0.9
    fp = np.array([0.6, 0.9], np.float32)
    gt = np.array([0.8, -np.inf], np.float32)
    c = froc_curve(fp, gt, n_images=2)
    pts = dict(zip(c["thresholds"], zip(c["fppi"], c["sensitivity"])))
    assert pts[np.float32(0.9)] == (0.5, 0.0)
    assert pts[np.float32(0.8)] == (0.5, 0.5)
    assert pts[np.float32(0.6)] == (1.0, 0.5)
    at = sensitivity_at(c, rates=(0.25, 0.5, 1.0))
    assert at == {0.25: 0.0, 0.5: 0.5, 1.0: 0.5}


def test_froc_empty_predictions():
    c = froc_curve(np.zeros(0), np.array([-np.inf, -np.inf]), n_images=3)
    assert c["n_lesions"] == 2 and sensitivity_at(c, rates=(1.0,)) == {1.0: 0.0}
