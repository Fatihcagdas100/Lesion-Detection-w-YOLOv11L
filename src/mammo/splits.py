"""Patient-level, density-stratified train/val/test split.

The split is computed once *before* any augmentation (rotation / tiling) and reused by every
stage, so rotated copies or tiles of the same mammogram - or another view of the same
patient - can never end up in different subsets.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from .io_utils import load_json, save_json

SPLITS = ("train", "val", "test")


def make_splits(cfg: dict) -> Path:
    meta = load_json(Path(cfg["paths"]["interim"]) / "metadata.json")
    ratios = cfg["split"]
    rng = random.Random(cfg.get("seed", 42))

    by_patient: dict[str, list[dict]] = defaultdict(list)
    for rec in meta["images"]:
        by_patient[rec["patient"]].append(rec)

    # stratum = most frequent density among the patient's images
    strata: dict[str, list[str]] = defaultdict(list)
    for pid, recs in by_patient.items():
        dens = Counter(r["density"] or "unknown" for r in recs).most_common(1)[0][0]
        strata[dens].append(pid)

    assignment: dict[str, str] = {}
    for dens in sorted(strata):
        patients = sorted(strata[dens])
        rng.shuffle(patients)
        total = sum(len(by_patient[p]) for p in patients)
        targets = {"train": ratios["train"] * total, "val": ratios["val"] * total}
        counts = Counter()
        n = len(patients)
        for i, pid in enumerate(patients):
            remaining = n - i
            # guarantee at least one patient in val and test when the stratum is big enough
            if n >= 3 and counts["val_p"] == 0 and remaining <= 2:
                split = "val"
            elif n >= 3 and counts["test_p"] == 0 and remaining <= 1:
                split = "test"
            elif counts["train"] < targets["train"]:
                split = "train"
            elif counts["val"] < targets["val"]:
                split = "val"
            else:
                split = "test"
            counts[split] += len(by_patient[pid])
            counts[f"{split}_p"] += 1
            assignment[pid] = split

    splits = {rec["id"]: assignment[rec["patient"]] for rec in meta["images"]}
    out = Path(cfg["paths"]["processed"]) / "splits.json"
    save_json(out, splits)

    table = defaultdict(Counter)
    for rec in meta["images"]:
        table[rec["density"] or "unknown"][splits[rec["id"]]] += 1
    print(f"{'density':>8} " + " ".join(f"{s:>6}" for s in SPLITS))
    for dens in sorted(table):
        print(f"{dens:>8} " + " ".join(f"{table[dens][s]:>6}" for s in SPLITS))
    return out


def load_splits(cfg: dict) -> dict[str, str]:
    path = Path(cfg["paths"]["processed"]) / "splits.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python main.py split` first")
    return load_json(path)
