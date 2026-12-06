"""Section 2.4 - ABC hyper-parameter optimisation of the density specific YOLO11L detectors.

Fitness = F1 on the validation tiles, F1 = 2PR / (P + R) with the mean precision / recall that
ultralytics reports for the best checkpoint of a (shortened) training run.
"""

from __future__ import annotations

import gc
import shutil
from pathlib import Path

from .abc_optimizer import ABCOptimizer, space_from_cfg
from .detection import abc_params_path, det_data_yaml, train_args
from .io_utils import save_json
from .metrics import f1


def _fitness_from_metrics(metrics) -> float:
    box = getattr(metrics, "box", None)
    if box is None:
        return 0.0
    return f1(float(box.mp), float(box.mr))


def optimize_density(cfg: dict, letter: str) -> dict:
    from ultralytics import YOLO

    acfg = cfg["abc"]
    data = det_data_yaml(cfg, letter)
    if not data.exists():
        raise FileNotFoundError(f"{data} not found - run `python main.py det-build` first")
    run_dir = Path(cfg["paths"]["runs"]) / "abc" / f"density_{letter}"

    def objective(params: dict, eval_id: int) -> float:
        import torch

        name = f"eval_{eval_id:04d}"
        args = train_args(cfg, params, acfg.get("eval_train"))
        try:
            model = YOLO(cfg["detection"]["model"])
            metrics = model.train(data=str(data), project=str(run_dir), name=name, exist_ok=True,
                                  plots=False, verbose=False, **args)
            fitness = _fitness_from_metrics(metrics)
        except torch.cuda.OutOfMemoryError:
            print(f"[ABC] eval {eval_id}: CUDA OOM -> fitness 0 (reduce detection.train.batch)")
            fitness = 0.0
        finally:
            if not acfg.get("keep_eval_weights", False):
                shutil.rmtree(run_dir / name / "weights", ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return fitness

    opt = ABCOptimizer(
        space=space_from_cfg(acfg["search_space"]),
        objective=objective,
        n_employed=acfg["n_employed"],
        n_onlookers=acfg["n_onlookers"],
        limit=acfg["limit"],
        max_cycles=acfg["max_cycles"],
        max_evaluations=acfg.get("max_evaluations"),
        seed=cfg.get("seed", 42),
        cache_path=run_dir / "abc_evaluations.json",
    )
    result = opt.run()
    result["density"] = letter
    save_json(abc_params_path(cfg, letter), result)
    print(f"[ABC] density {letter}: best val F1 {result['best_fitness']:.4f}")
    print(f"[ABC] best params -> {abc_params_path(cfg, letter)}")
    return result
