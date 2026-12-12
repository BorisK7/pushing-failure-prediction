"""Таблицы и графики по результатам: прогноз (S_t) и сравнение учебных планов."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pushfail.predictor import FEATURES  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
LABEL = {"uniform": "случайный выбор", "plr": "PLR", "predictor_static": "прогноз без уровня",
         "predictor_level": "прогноз с уровнем"}
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})


def ci(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(reps, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def predictor_figures():
    p = RES / "predictor"
    if not (p / "test_predictions.csv.gz").exists():
        return
    pred = pd.read_csv(p / "test_predictions.csv.gz")
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for name in ["logreg", "lgbm", "pointnet", "одна мера: индекс EGAD"]:
        d = pred[pred.model == name]
        if d.empty:
            continue
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(d.g, bins) - 1, 0, 9)
        xs = [d.g[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ys = [d.F[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ax.plot(xs, ys, "o-", ms=3, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("прогноз вероятности неудачи")
    ax.set_ylabel("наблюдаемая доля неудач")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png")

    shapes = pd.read_csv(ROOT / "data" / "shapes.csv").set_index("sid")
    lab = pred[pred.model == "lgbm"].groupby("shape_id").agg(F=("F", "mean"))
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(7.2, 1.9), sharey=True)
    for ax, f in zip(axes, FEATURES):
        ax.scatter(shapes.loc[lab.index, f], lab.F, s=2, alpha=0.4)
        ax.set_xlabel(f, fontsize=7)
    axes[0].set_ylabel("доля неудач")
    fig.tight_layout()
    fig.savefig(FIG / "features_vs_failure.png")


def curriculum_tables(threshold=None):
    runs = sorted((RES / "runs").glob("*_s*"))
    rows, curves = [], {}
    for r in runs:
        if not (r / "log.csv").exists():
            continue
        a = json.load(open(r / "args.json"))
        log = pd.read_csv(r / "log.csv")
        curves.setdefault(a["sampler"], []).append(log)
        rows.append({"sampler": a["sampler"], "seed": a["seed"], "final_test_success": log.test_success.iloc[-1],
                     "final_pos_err": log.test_pos_err.iloc[-1], "final_rot_err": log.test_rot_err.iloc[-1],
                     "auc_curve": np.trapezoid(log.test_success, log.timesteps) / log.timesteps.iloc[-1]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    if threshold is None:
        u = df[df.sampler == "uniform"].final_test_success
        threshold = round(0.8 * u.mean(), 2) if len(u) else 0.5
    steps = []
    for s, logs in curves.items():
        for k, log in enumerate(logs):
            hit = log[log.test_success >= threshold]
            steps.append({"sampler": s, "run": k, "steps_to_threshold": hit.timesteps.iloc[0] if len(hit) else np.nan})
    st = pd.DataFrame(steps)
    summary = []
    for s, d in df.groupby("sampler"):
        lo, hi = ci(d.final_test_success)
        stp = st[st.sampler == s].steps_to_threshold
        summary.append({"sampler": LABEL.get(s, s), "seeds": len(d), "final_success": d.final_test_success.mean(),
                        "ci_lo": lo, "ci_hi": hi, "curve_auc": d.auc_curve.mean(),
                        "pos_err_cm": 100 * d.final_pos_err.mean(), "rot_err_deg": np.degrees(d.final_rot_err.mean()),
                        f"steps_to_{threshold}": stp.mean(), "reached": f"{stp.notna().sum()}/{len(stp)}"})
    summary = pd.DataFrame(summary)
    summary.to_csv(RES / "curriculum_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for s, logs in curves.items():
        t = logs[0].timesteps.to_numpy()
        m = np.array([l.test_success.to_numpy()[: len(t)] for l in logs if len(l) >= len(t)])
        ax.plot(t / 1e6, m.mean(0), label=LABEL.get(s, s))
        if len(m) > 1:
            ax.fill_between(t / 1e6, m.min(0), m.max(0), alpha=0.15)
    ax.set_xlabel("шаги обучения, млн")
    ax.set_ylabel("доля успехов на S_t")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "curriculum_curves.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    predictor_figures()
    curriculum_tables()
