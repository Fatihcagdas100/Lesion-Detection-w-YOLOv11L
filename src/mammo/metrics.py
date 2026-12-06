"""Small metric helpers (no scikit-learn dependency)."""

from __future__ import annotations

import numpy as np


def f1(p: float, r: float) -> float:
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def classification_report(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    per_class = {}
    for i, l in enumerate(labels):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        per_class[l] = {"precision": float(prec), "recall": float(rec), "f1": f1(prec, rec), "support": int(cm[i, :].sum())}
    present = [l for l in labels if per_class[l]["support"] > 0]
    total = int(cm.sum())
    return {
        "accuracy": float(np.trace(cm) / total) if total else 0.0,
        "macro_f1": float(np.mean([per_class[l]["f1"] for l in present])) if present else 0.0,
        "weighted_f1": float(sum(per_class[l]["f1"] * per_class[l]["support"] for l in present) / total) if total else 0.0,
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
    }


def markdown_table(header: list[str], rows: list[list]) -> str:
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)
