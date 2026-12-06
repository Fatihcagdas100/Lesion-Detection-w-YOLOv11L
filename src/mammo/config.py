"""Configuration loading with dotted-key command line overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"

DENSITY_LETTERS = ("A", "B", "C", "D")
ACR_TO_LETTER = {1: "A", 2: "B", 3: "C", 4: "D"}


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> dict:
    """Load the YAML config, apply ``key.sub=value`` overrides and resolve paths.

    Every entry under ``paths`` is converted to an absolute :class:`Path`
    (relative paths are resolved against the repository root).
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for item in overrides or ():
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        _set_dotted(cfg, key.strip(), yaml.safe_load(raw))

    for name, value in list(cfg["paths"].items()):
        p = Path(value)
        cfg["paths"][name] = p if p.is_absolute() else (ROOT / p).resolve()
    return cfg


def resolve_device(cfg: dict) -> str:
    """Return an ultralytics style device string ("cpu", "0", "0,1")."""
    device = str(cfg.get("device", "auto"))
    if device == "auto":
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    return device


def torch_device(cfg: dict):
    import torch

    dev = resolve_device(cfg)
    if dev == "cpu":
        return torch.device("cpu")
    return torch.device(f"cuda:{dev.split(',')[0]}")
