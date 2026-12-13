"""Calcification clusters: group individually annotated calcifications into cluster boxes.

INbreast outlines every single calcification (thousands of tiny boxes) and adds a few
radiologist-drawn "Cluster" ROIs; CBIS-DDSM and VinDr-Mammo draw one region per calcification
group. Clinically the cluster is what gets reported. To give every dataset the same target the
INbreast calcifications are merged here:

* two annotations are *linked* when the gap between their boxes is at most ``distance_mm``
  (single linkage, so a chain of nearby calcifications forms one group),
* a group with at least ``min_count`` calcifications, or one that touches a radiologist "Cluster"
  ROI, becomes a cluster; its box is the union of its members plus ``margin_mm``,
* smaller groups (isolated calcifications) are returned separately as *ignore* regions: they are
  not training targets, and detections on them are neither hits nor false positives.
"""

from __future__ import annotations

import numpy as np

DEFAULTS = {"mode": "cluster", "distance_mm": 5.0, "min_count": 3, "margin_mm": 1.0,
            "cluster_names": ["cluster"]}


def calc_cfg(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("calcification") or {})}


def box_gaps(boxes: np.ndarray) -> np.ndarray:
    """``(n, n)`` gap between xyxy boxes (0 when they overlap or touch)."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    dx = np.maximum(0, np.maximum(b[:, None, 0] - b[None, :, 2], b[None, :, 0] - b[:, None, 2]))
    dy = np.maximum(0, np.maximum(b[:, None, 1] - b[None, :, 3], b[None, :, 1] - b[:, None, 3]))
    return np.hypot(dx, dy)


def link_groups(boxes: np.ndarray, max_gap: float) -> list[list[int]]:
    """Connected components of the "gap <= max_gap" graph (single linkage)."""
    n = len(boxes)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ii, jj = np.nonzero(np.triu(box_gaps(boxes) <= max_gap, k=1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def cluster_lesions(lesions: list[dict], calc_cls: int, spacing_mm: float, ccfg: dict,
                    width: float, height: float) -> tuple[list[dict], list[dict]]:
    """Replace the calcification lesions of one image by cluster boxes.

    Returns ``(lesions, ignore)``: other classes unchanged + one lesion per cluster (with
    ``n_calcifications``), and the isolated calcification groups as ignore regions.
    """
    others = [l for l in lesions if l["cls"] != calc_cls]
    calcs = [l for l in lesions if l["cls"] == calc_cls]
    if not calcs:
        return others, []
    names = {n.lower() for n in ccfg["cluster_names"]}
    is_roi_cluster = np.array([l.get("name", "").lower() in names for l in calcs])
    boxes = np.array([l["box"] for l in calcs], np.float32)
    margin = ccfg["margin_mm"] / spacing_mm
    clusters, ignore = [], []
    for g in link_groups(boxes, ccfg["distance_mm"] / spacing_mm):
        n_calc = int((~is_roi_cluster[g]).sum())
        b = boxes[g]
        box = [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())]
        if n_calc >= ccfg["min_count"] or is_roi_cluster[g].any():
            box = [max(0.0, box[0] - margin), max(0.0, box[1] - margin),
                   min(float(width), box[2] + margin), min(float(height), box[3] + margin)]
            clusters.append({"cls": calc_cls, "name": "cluster", "box": box, "n_calcifications": n_calc})
        else:
            ignore.append({"cls": calc_cls, "name": "isolated", "box": box, "n_calcifications": n_calc})
    return others + clusters, ignore
