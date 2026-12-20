"""Проверочная серия плана по целям: goal_sN против uniform_sN, N = 5..36 (условия в cloud/kaggle/goal_confirm_plan.md).

Главный показатель: шаги до 45% успеха на S_t; не достигшие порога считаются хуже любого достигшего.
Критерий: парный Уилкоксон, двусторонний. Пилот (N = 0..4) в вывод не входит.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
THR, CENS = 0.45, 99.0  # не достигшие порога: значение больше любого возможного


def metrics(path):
    l = pd.read_csv(path).drop_duplicates("timesteps", keep="last").sort_values("timesteps")
    hit = l[l.test_success >= THR]
    return {"steps": hit.timesteps.iloc[0] / 1e6 if len(hit) else CENS, "final": l.test_success.iloc[-1],
            "auc": np.trapezoid(l.test_success, l.timesteps) / l.timesteps.iloc[-1], "T": l.timesteps.iloc[-1] / 1e6}


def log(sampler, s):
    flat = ROOT / f"results/runs/{sampler}_s{s}/log.csv"   # раскладка публичного репозитория
    if flat.exists():
        return flat
    if sampler == "uniform" and s == 0:
        return ROOT / "results_kaggle/pushfail-pilotb-s0/results/runs/pilotB_s0/log.csv"
    return ROOT / f"results_kaggle/pushfail-{sampler}-s{s}/results/runs/{sampler}_s{s}/log.csv"


def main(seeds):
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for s in seeds:
        g, u = log("goal", s), log("uniform", s)
        if not (g.exists() and u.exists()):
            continue
        mg, mu = metrics(g), metrics(u)
        if mg["T"] < 4.99:  # незавершённый запуск не сравниваем
            continue
        rows.append({"seed": s, **{f"{k}_goal": v for k, v in mg.items()}, **{f"{k}_unif": v for k, v in mu.items()}})
    d = pd.DataFrame(rows)
    n = len(d)
    print(f"пар: {n}")
    diff = d.steps_goal - d.steps_unif
    print(f"шаги до 45%, медиана: план по целям {d.steps_goal.median():.3f}, случайный {d.steps_unif.median():.3f} млн")
    print(f"не достигли порога: {(d.steps_goal == CENS).sum()} / {(d.steps_unif == CENS).sum()}")
    print(f"быстрее/медленнее/равно: {(diff < 0).sum()}/{(diff > 0).sum()}/{(diff == 0).sum()}")
    if n >= 2 and (diff != 0).any():
        print(f"Уилкоксон (шаги), двусторонний: p = {wilcoxon(d.steps_goal, d.steps_unif).pvalue:.4f}")
    for k, name in (("final", "итоговый успех"), ("auc", "площадь под кривой")):
        dd = d[f"{k}_goal"] - d[f"{k}_unif"]
        p = wilcoxon(d[f"{k}_goal"], d[f"{k}_unif"]).pvalue if n >= 2 else float("nan")
        print(f"{name}: {d[f'{k}_goal'].mean():.3f} против {d[f'{k}_unif'].mean():.3f}, лучше в {(dd > 0).sum()} из {n}, p = {p:.4f}")
    rng = np.random.default_rng(0)
    b = [np.median(d.steps_unif.values[i]) - np.median(d.steps_goal.values[i])
         for i in (rng.integers(0, n, n) for _ in range(10000))]
    print(f"разность медиан шагов (случайный - по целям): {d.steps_unif.median() - d.steps_goal.median():.3f}, "
          f"95% бутстрэп [{np.percentile(b, 2.5):.3f}; {np.percentile(b, 97.5):.3f}]")
    d.to_csv(ROOT / "results" / "goal_confirm_pairs.csv", index=False)
    return d


if __name__ == "__main__":
    lo, hi = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (5, 36)
    main(range(lo, hi + 1))
