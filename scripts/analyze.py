"""Итоговый анализ: сравнение способов выбора форм и графики прогноза.

Читает журналы запусков из results/runs/*/log.csv (или results_kaggle/*/results/runs) и результаты
fit_predictors.py из results/predictor. Пишет таблицы в results/final и рисунки в results/final/figures.
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"
FIG = OUT / "figures"
NAMES = {"uniform": "Случайный выбор", "plr": "Приоритетное повторение", "predictor_static": "План по форме",
         "predictor_level": "План по форме и уровню",
         "goal": "План с учётом целевой позы"}
THRESHOLD = 0.45
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix"})

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))  # десятичная запятая на осях


def load_runs():
    runs = []
    logs = sorted(ROOT.glob("results_kaggle/*/results/runs/*/log.csv")) or sorted(ROOT.glob("results/runs/*/log.csv"))
    for f in logs:
        name = f.parent.name
        if name.startswith("pilotA"):
            continue
        if name.startswith("pilotB"):            # пробный запуск B совпадает с базовым запуском зерна 0
            sampler, seed = "uniform", 0
        else:
            sampler, seed = name.rsplit("_s", 1)[0], int(name.rsplit("_s", 1)[1])
        log = pd.read_csv(f).drop_duplicates("timesteps", keep="last").sort_values("timesteps")
        runs.append({"sampler": sampler, "seed": seed, "log": log, "done": (f.parent / "DONE").exists()})
    return runs


def summarize(runs):
    rows = []
    for r in runs:
        l = r["log"]
        hit = l[l.test_success >= THRESHOLD]
        rows.append({"sampler": r["sampler"], "seed": r["seed"], "done": r["done"],
                     "final_success": l.test_success.iloc[-1],
                     "final_pos_err_cm": 100 * l.test_pos_err.iloc[-1],
                     "final_rot_err_deg": np.degrees(l.test_rot_err.iloc[-1]),
                     "curve_auc": np.trapezoid(l.test_success, l.timesteps) / l.timesteps.iloc[-1],
                     "steps_to_threshold_m": hit.timesteps.iloc[0] / 1e6 if len(hit) else np.nan,
                     "steps_m": l.timesteps.iloc[-1] / 1e6})
    per_run = pd.DataFrame(rows).sort_values(["sampler", "seed"])
    per_run.to_csv(OUT / "curriculum_per_run.csv", index=False)

    base = per_run[per_run.sampler == "uniform"].set_index("seed")
    summ = []
    for s, d in per_run.groupby("sampler"):
        d = d.set_index("seed")
        row = {"Способ": NAMES.get(s, s), "запусков": len(d)}
        for col, label in (("final_success", "итоговый успех"), ("curve_auc", "площадь под кривой"),
                           ("steps_to_threshold_m", f"шаги до {THRESHOLD:.0%}, млн")):
            row[label] = f"{d[col].mean():.3f} ± {d[col].std(ddof=1):.3f}" if len(d) > 1 else f"{d[col].mean():.3f}"
            if s != "uniform":
                common = d.index.intersection(base.index)
                diff = (d.loc[common, col] - base.loc[common, col]).dropna()
                row[f"{label}: разность с случайным"] = f"{diff.mean():+.3f} (зёрен {len(diff)}, лучше в {int((diff * (-1 if 'шаги' in label else 1) > 0).sum())})"
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "curriculum_summary.csv", index=False)
    return per_run, summ


def curves_figure(runs):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    colors = {"uniform": "#555555", "plr": "#d95f02", "predictor_static": "#7570b3", "predictor_level": "#1b9e77", "goal": "#c2185b"}
    grid = np.arange(0, 5.0001e6, 250_000)
    for s in ["uniform", "plr", "predictor_static", "predictor_level", "goal"]:
        # у плана с учётом целевой позы только 32 заранее заданных запуска (начальные значения 5–36), пробные 0–4 не входят
        ys = [np.interp(grid, r["log"].timesteps, r["log"].test_success) for r in runs
              if r["sampler"] == s and not (s == "goal" and r["seed"] < 5)]
        if not ys:
            continue
        ys = np.array(ys)
        ax.plot(grid / 1e6, ys.mean(0), color=colors[s], label=f"{NAMES[s]} (n={len(ys)})", lw=1.2)
        if s in ("uniform", "goal"):  # межквартильный размах только для двух основных способов
            ax.fill_between(grid / 1e6, *np.percentile(ys, [25, 75], axis=0), color=colors[s], alpha=0.15, lw=0)
    ax.set_xlabel("шаги обучения, млн")
    ax.set_ylabel("доля успехов на S$_t$")
    ax.legend(fontsize=6, frameon=False)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    fig.savefig(FIG / "curriculum_curves.png")


def predictor_figures():
    p = ROOT / "results" / "predictor"
    if not (p / "test_predictions.csv.gz").exists():
        return
    pred = pd.read_csv(p / "test_predictions.csv.gz")
    show = {"lgbm": "Градиентный бустинг", "pointnet": "Нейросеть по контуру", "logreg": "Лог. регрессия",
            "одна мера: доля невыпуклости": "Доля невыпуклости", "только уровень c": "Только уровень c"}
    # калибровка
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    for m, label in show.items():
        d = pred[pred.model == m]
        if d.empty:
            continue
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(d.g, bins) - 1, 0, 9)
        xs = [d.g[idx == b].mean() for b in range(10) if (idx == b).sum() >= 30]
        ys = [d.F[idx == b].mean() for b in range(10) if (idx == b).sum() >= 30]
        ax.plot(xs, ys, "o-", ms=2.5, lw=1, label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set_xlabel("прогноз вероятности неудачи")
    ax.set_ylabel("наблюдаемая доля неудач")
    ax.legend(fontsize=6, frameon=False)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png")
    # корреляция внутри контрольной точки по уровням
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rows = []
    for m, label in show.items():
        d = pred[pred.model == m]
        if d.empty or m == "только уровень c":
            continue
        # ρ считается внутри каждой контрольной точки (уровень фиксирован), затем усредняется по интервалу уровня
        per_ck = d.groupby("level").apply(lambda x: spearmanr(x.g, x.F).statistic, include_groups=False).rename("rho").reset_index()
        per_ck["lb"] = pd.cut(per_ck.level, [0, 0.3, 0.45, 0.55, 0.62, 1.0])
        r = per_ck.groupby("lb", observed=True).rho.mean()
        ax.plot([iv.mid for iv in r.index], r.values, "o-", ms=2.5, lw=1, label=label)
        rows += [{"model": m, "level_bin": str(iv), "rho": v} for iv, v in r.items()]
    ceil = json.load(open(p / "reliability_ceiling.json"))["max_rho_with_observed"] if (p / "reliability_ceiling.json").exists() else None
    if ceil:
        ax.axhline(ceil, color="k", ls="--", lw=0.7, label="потолок надёжности")
    ax.set_xlabel("уровень политики c")
    ax.set_ylabel("ρ Спирмена внутри точки")
    ax.set_ylim(0.0, 0.7)
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center")
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    fig.savefig(FIG / "rho_by_level.png")
    pd.DataFrame(rows).to_csv(OUT / "rho_by_level.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    per_run, summ = summarize(runs)
    print(per_run.round(3).to_string(index=False))
    print(summ.to_string(index=False))
    curves_figure(runs)
    predictor_figures()


if __name__ == "__main__":
    sys.exit(main())
