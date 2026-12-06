import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mammo.abc_optimizer import ABCOptimizer, Param  # noqa: E402

SPACE = [Param("a", -5.0, 5.0), Param("b", -5.0, 5.0), Param("lr", 1e-5, 1e-1, log=True)]
TARGET = {"a": 1.5, "b": -2.0, "lr": 1e-3}


def objective(p, _eval_id):
    d = (p["a"] - TARGET["a"]) ** 2 + (p["b"] - TARGET["b"]) ** 2 + (np.log10(p["lr"]) + 3) ** 2
    return float(1.0 / (1.0 + d))  # in (0, 1] like an F1 score


def test_abc_finds_optimum():
    res = ABCOptimizer(SPACE, objective, n_employed=10, n_onlookers=10, limit=5, max_cycles=150,
                       seed=0, log=lambda *_: None).run()
    assert res["best_fitness"] > 0.97
    assert abs(res["best_params"]["a"] - 1.5) < 0.2
    assert abs(np.log10(res["best_params"]["lr"]) + 3) < 0.2


def test_log_decode_bounds():
    p = Param("lr", 1e-5, 1e-2, log=True)
    assert np.isclose(p.decode(0.0), 1e-5) and np.isclose(p.decode(1.0), 1e-2)
    assert np.isclose(p.decode(0.5), 10 ** -3.5)


def test_budget_and_resume(tmp_path):
    calls = []

    def counted(p, i):
        calls.append(i)
        return objective(p, i)

    cache = tmp_path / "cache.json"
    kw = dict(n_employed=4, n_onlookers=4, limit=3, max_cycles=50, seed=1, cache_path=cache, log=lambda *_: None)
    first = ABCOptimizer(SPACE, counted, max_evaluations=20, **kw).run()
    assert first["evaluations"] == 20
    n_first = len(calls)

    # resuming with a larger budget replays the cached part without calling the objective again
    second = ABCOptimizer(SPACE, counted, max_evaluations=40, **kw).run()
    assert second["evaluations"] == 40
    assert len(calls) - n_first <= 20
    assert second["best_fitness"] >= first["best_fitness"]
