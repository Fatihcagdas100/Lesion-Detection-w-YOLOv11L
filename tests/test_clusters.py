import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mammo.clusters import DEFAULTS, box_gaps, cluster_lesions, link_groups  # noqa: E402
from mammo.evaluation import centres_in, hit_matrix, image_events  # noqa: E402

MASS, CALC = 0, 1
CFG = {**DEFAULTS, "distance_mm": 1.0, "min_count": 3, "margin_mm": 0.0}  # 1 mm = 10 px at 0.1 mm/px


def calc(x, y, s=4, name="Calcification"):
    return {"cls": CALC, "name": name, "box": [x, y, x + s, y + s]}


def test_box_gaps():
    g = box_gaps(np.array([[0, 0, 10, 10], [5, 5, 15, 15], [13, 0, 20, 10], [10, 14, 20, 20]], np.float32))
    assert g[0, 1] == 0                      # overlap
    assert g[0, 2] == 3                      # 3 px apart horizontally
    assert np.isclose(g[0, 3], 4)            # touches x, 4 px apart vertically
    assert np.allclose(g, g.T)


def test_single_linkage_chains():
    boxes = np.array([[0, 0, 2, 2], [8, 0, 10, 2], [16, 0, 18, 2], [100, 100, 102, 102]], np.float32)
    assert link_groups(boxes, 6) == [[0, 1, 2], [3]]
    assert link_groups(boxes, 5) == [[0], [1], [2], [3]]


def test_cluster_and_isolated():
    lesions = [calc(0, 0), calc(10, 0), calc(20, 5),                 # 3 linked -> cluster
               calc(200, 200), calc(210, 200),                       # only 2 -> ignore
               calc(400, 400),                                       # single -> ignore
               {"cls": MASS, "name": "Mass", "box": [50, 50, 150, 150]}]
    out, ignore = cluster_lesions(lesions, CALC, 0.1, CFG, 1000, 1000)
    masses = [l for l in out if l["cls"] == MASS]
    clusters = [l for l in out if l["cls"] == CALC]
    assert len(masses) == 1 and masses[0]["box"] == [50, 50, 150, 150]
    assert len(clusters) == 1 and clusters[0]["box"] == [0, 0, 24, 9] and clusters[0]["n_calcifications"] == 3
    assert sorted(l["n_calcifications"] for l in ignore) == [1, 2]


def test_radiologist_cluster_roi_is_always_a_cluster():
    lesions = [{"cls": CALC, "name": "Cluster", "box": [100, 100, 160, 160]}, calc(150, 150)]
    out, ignore = cluster_lesions(lesions, CALC, 0.1, CFG, 1000, 1000)
    assert len(out) == 1 and out[0]["box"] == [100, 100, 160, 160] and out[0]["n_calcifications"] == 1
    assert ignore == []


def test_margin_is_clipped_to_image():
    lesions = [calc(0, 0), calc(5, 0), calc(10, 0)]
    out, _ = cluster_lesions(lesions, CALC, 0.1, {**CFG, "margin_mm": 1.0}, 16, 16)
    assert out[0]["box"] == [0, 0, 16, 14]


def test_predictions_on_ignore_regions_are_not_false_positives():
    gt = np.array([[0, 0, 50, 50]], np.float32)
    pred = np.array([[0, 0, 50, 50], [200, 200, 210, 210], [500, 500, 510, 510]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    ignored = centres_in(pred, np.array([[195, 195, 215, 215]], np.float32))
    assert ignored.tolist() == [False, True, False]
    fp, g = image_events(scores, hit_matrix(pred, gt, 0.3), ignored)
    assert fp.tolist() == [np.float32(0.7)] and g.tolist() == [np.float32(0.9)]
