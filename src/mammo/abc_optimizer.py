"""Artificial Bee Colony (Karaboga & Basturk, 2007) for black-box maximisation.

The search runs in the unit hyper-cube; each dimension is mapped to its real range
(optionally on a log scale, which suits learning rate / weight decay spanning decades).

Resumability: every objective call is cached on disk (keyed by the candidate vector) and
the random generator is seeded, so re-running after an interruption replays the same
trajectory instantly from the cache and continues where it stopped.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass
class Param:
    name: str
    low: float
    high: float
    log: bool = False

    def decode(self, u: float) -> float:
        u = float(np.clip(u, 0.0, 1.0))
        if self.log:
            return float(math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low))))
        return float(self.low + u * (self.high - self.low))


def space_from_cfg(space_cfg: dict) -> list[Param]:
    return [Param(name, float(s["low"]), float(s["high"]), bool(s.get("log", False))) for name, s in space_cfg.items()]


class _BudgetExhausted(Exception):
    pass


class ABCOptimizer:
    def __init__(
        self,
        space: list[Param],
        objective: Callable[[dict, int], float],
        n_employed: int = 10,
        n_onlookers: int = 10,
        limit: int = 5,
        max_cycles: int = 100,
        max_evaluations: int | None = None,
        seed: int = 42,
        cache_path: str | Path | None = None,
        log: Callable[[str], None] = print,
    ):
        self.space = space
        self.objective = objective
        self.sn = int(n_employed)
        self.n_onlookers = int(n_onlookers)
        self.limit = int(limit)
        self.max_cycles = int(max_cycles)
        self.max_evaluations = int(max_evaluations) if max_evaluations else None
        self.rng = np.random.default_rng(seed)
        self.cache_path = Path(cache_path) if cache_path else None
        self.log = log
        self.n_calls = 0
        self.cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as f:
                for rec in json.load(f):
                    self.cache[rec["key"]] = rec
            self.log(f"[ABC] resumed with {len(self.cache)} cached evaluations")
        self.best_x: np.ndarray | None = None
        self.best_f = -math.inf
        self.history: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def decode(self, x: np.ndarray) -> dict:
        return {p.name: p.decode(u) for p, u in zip(self.space, x)}

    @staticmethod
    def _key(x: np.ndarray) -> str:
        return ",".join(f"{v:.8f}" for v in x)

    def _save_cache(self):
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(sorted(self.cache.values(), key=lambda r: r["eval_id"]), f, indent=1)
        tmp.replace(self.cache_path)

    def evaluate(self, x: np.ndarray) -> float:
        if self.max_evaluations is not None and self.n_calls >= self.max_evaluations:
            raise _BudgetExhausted
        self.n_calls += 1
        key = self._key(x)
        if key in self.cache:
            fit = float(self.cache[key]["fitness"])
        else:
            params = self.decode(x)
            eval_id = len(self.cache)
            t0 = time.time()
            fit = float(self.objective(params, eval_id))
            if not math.isfinite(fit):
                fit = 0.0
            self.cache[key] = {"key": key, "eval_id": eval_id, "params": params, "fitness": fit,
                               "seconds": round(time.time() - t0, 1)}
            self._save_cache()
            self.log(f"[ABC] eval {eval_id:4d} F1={fit:.4f} " + " ".join(f"{k}={v:.5g}" for k, v in params.items()))
        if fit > self.best_f:
            self.best_f, self.best_x = fit, x.copy()
        return fit

    def _neighbour(self, X: np.ndarray, i: int) -> np.ndarray:
        """v_ij = x_ij + phi * (x_ij - x_kj) for one random dimension j and partner k != i."""
        v = X[i].copy()
        j = int(self.rng.integers(len(self.space)))
        k = int(self.rng.choice([n for n in range(self.sn) if n != i])) if self.sn > 1 else i
        phi = self.rng.uniform(-1.0, 1.0)
        v[j] = np.clip(X[i, j] + phi * (X[i, j] - X[k, j]), 0.0, 1.0)
        return v

    def _greedy(self, X, F, trials, i):
        v = self._neighbour(X, i)
        fv = self.evaluate(v)
        if fv > F[i]:
            X[i], F[i], trials[i] = v, fv, 0
        else:
            trials[i] += 1

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        D = len(self.space)
        X = self.rng.random((self.sn, D))
        F = np.full(self.sn, -np.inf)
        trials = np.zeros(self.sn, dtype=int)
        cycle = 0
        try:
            for i in range(self.sn):  # initial food sources
                F[i] = self.evaluate(X[i])
            while cycle < self.max_cycles:
                # employed bees
                for i in range(self.sn):
                    self._greedy(X, F, trials, i)
                # onlooker bees - roulette wheel on fitness (F1 >= 0)
                w = np.maximum(F, 0.0) + 1e-9
                probs = w / w.sum()
                for _ in range(self.n_onlookers):
                    i = int(self.rng.choice(self.sn, p=probs))
                    self._greedy(X, F, trials, i)
                # scout bee - abandon the most exhausted source
                i = int(np.argmax(trials))
                if trials[i] > self.limit:
                    X[i] = self.rng.random(D)
                    F[i] = self.evaluate(X[i])
                    trials[i] = 0
                cycle += 1
                self.history.append({"cycle": cycle, "best_fitness": self.best_f, "evaluations": self.n_calls})
                self.log(f"[ABC] cycle {cycle}/{self.max_cycles} best F1={self.best_f:.4f} calls={self.n_calls}")
        except _BudgetExhausted:
            self.log(f"[ABC] evaluation budget ({self.max_evaluations}) exhausted at cycle {cycle}")
        return {
            "best_params": self.decode(self.best_x) if self.best_x is not None else None,
            "best_fitness": self.best_f,
            "cycles": cycle,
            "evaluations": self.n_calls,
            "unique_evaluations": len(self.cache),
            "history": self.history,
        }
