"""Обучение и проверка моделей прогноза g(x(s), c).

Метки: доли неудач контрольных точек базовых политик (results/labels/episodes.csv.gz).
Обучение на S_g, итоговая проверка на S_t и на оценочном наборе EGAD (49 форм).
Выбор модели для учебного плана делается кросс-валидацией на S_g, без S_t.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pushfail.predictor import FEATURES, FailurePredictor, PortablePredictor, brier, ece  # noqa: E402
from pushfail.shapes import principal_frame, resample_contour  # noqa: E402

OUT = ROOT / "results" / "predictor"
NAMES = {"deficit": "доля невыпуклости", "elongation": "вытянутость", "n_concavities": "число вогнутостей",
         "inertia_ratio": "отношение моментов", "egad_complexity": "индекс EGAD"}


def labels(ep: pd.DataFrame) -> pd.DataFrame:
    g = ep.groupby(["run", "timesteps", "shape_id"]).agg(level=("level", "first"), n=("success", "size"),
                                                         s=("success", "sum")).reset_index()
    g["k"] = g.n - g.s
    g["F"] = g.k / g.n
    return g


def metrics(g, F, k=None, n=None):
    hard = F >= 0.5
    out = {"brier": brier(g, F), "ece": ece(g, F)}
    out["auc"] = float(roc_auc_score(hard, g)) if 0 < hard.sum() < len(hard) else np.nan
    return out


def bootstrap(fn, groups, reps=1000, seed=0):
    """Доверительный интервал 95% бутстрэпом по формам."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {u: np.where(groups == u)[0] for u in uniq}
    vals = []
    for _ in range(reps):
        pick = rng.choice(uniq, size=len(uniq))
        idx = np.concatenate([idx_by[u] for u in pick])
        vals.append(fn(idx))
    return np.nanpercentile(vals, [2.5, 97.5]).tolist()


def make(kind, use_level, contours, feats=None):
    return FailurePredictor(kind, features=feats, use_level=use_level, contours=contours)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "results" / "labels" / "episodes.csv.gz"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    shapes_df = pd.read_csv(ROOT / "data" / "shapes.csv").set_index("sid", drop=False)
    shapes = {s.sid: s for s in pickle.load(open(ROOT / "data" / "shapes.pkl", "rb"))}
    contours = {sid: principal_frame(resample_contour(s.vertices, 128)) for sid, s in shapes.items()}
    ep = pd.read_csv(args.labels)
    lab = labels(ep)
    lab = lab.join(shapes_df[FEATURES + ["split"]], on="shape_id")
    train = lab[lab.split == "predictor"].reset_index(drop=True)
    tests = {"test": lab[lab.split == "test"].reset_index(drop=True),
             "eval49": lab[lab.split == "eval"].reset_index(drop=True)}
    Ftr = train.set_index("shape_id")
    print(f"обучение: {train.shape_id.nunique()} форм x {train[['run', 'timesteps']].drop_duplicates().shape[0]} "
          f"контрольных точек; проверка: {tests['test'].shape_id.nunique()} + {tests['eval49'].shape_id.nunique()} форм")

    specs = {"logreg": ("logreg", None), "lgbm": ("lgbm", None), "pointnet": ("pointnet", None)}
    for f in FEATURES:
        specs[f"одна мера: {NAMES[f]}"] = ("logreg", [f])
    specs["только уровень c"] = ("logreg", [])   # без формы: что даёт сама форма поверх уровня политики

    # ---- кросс-валидация на S_g для выбора модели учебного плана ----
    cv = []
    gkf = GroupKFold(n_splits=5)
    for name in ["logreg", "lgbm", "pointnet"]:
        kind, feats = specs[name]
        pred = np.zeros(len(train))
        for tr, va in gkf.split(train, groups=train.shape_id):
            m = make(kind, True, contours, feats).fit(Ftr.iloc[tr], train.level.iloc[tr], train.k.iloc[tr], train.n.iloc[tr])
            pred[va] = m.predict(Ftr.iloc[va], train.level.iloc[va].to_numpy())
        cv.append({"model": name, **metrics(pred, train.F.to_numpy())})
    cv = pd.DataFrame(cv)
    cv.to_csv(OUT / "cv_predictor_split.csv", index=False)
    print("кросс-валидация на S_g:\n", cv.round(4).to_string(index=False))
    best = cv.sort_values("brier").iloc[0].model

    # ---- обучение на всём S_g и проверка ----
    rows, models = [], {}
    preds_store = []
    for name, (kind, feats) in specs.items():
        m = make(kind, True, contours, feats).fit(Ftr, train.level, train.k, train.n)
        models[name] = m
        for tname, T in tests.items():
            g = m.predict(T.set_index("shape_id"), T.level.to_numpy())
            F = T.F.to_numpy()
            met = metrics(g, F)
            groups = T.shape_id.to_numpy()
            ci_b = bootstrap(lambda i: brier(g[i], F[i]), groups)
            ci_a = bootstrap(lambda i: roc_auc_score(F[i] >= 0.5, g[i]) if 0 < (F[i] >= 0.5).sum() < len(i) else np.nan, groups)
            # внутри одной контрольной точки уровень фиксирован: здесь видно, различает ли прогноз сами формы
            grp = pd.DataFrame({"g": g, "F": F, "ck": T.run + "_" + T.timesteps.astype(str)})
            rho_w = grp.groupby("ck").apply(lambda d: spearmanr(d.g, d.F).statistic if d.g.nunique() > 1 else np.nan,
                                            include_groups=False)
            rows.append({"set": tname, "model": name, **met, "brier_lo": ci_b[0], "brier_hi": ci_b[1],
                         "auc_lo": ci_a[0], "auc_hi": ci_a[1], "rho_within": float(np.nanmean(rho_w))})
            if tname == "test":
                preds_store.append(pd.DataFrame({"model": name, "shape_id": groups, "level": T.level, "g": g, "F": F}))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "test_metrics.csv", index=False)
    pd.concat(preds_store).to_csv(OUT / "test_predictions.csv.gz", index=False)
    print(res.round(4).to_string(index=False))

    # ---- потолок: надёжность доли неудач по половинам эпизодов (внутри контрольной точки) ----
    e = ep.join(shapes_df[["split"]], on="shape_id")
    e = e[e.split == "test"].copy()
    e["half"] = (e.episode_seed % 1000) % 2
    h = e.groupby(["run", "timesteps", "shape_id", "half"]).success.mean().unstack("half")
    rel = h.groupby(level=["run", "timesteps"]).apply(lambda d: spearmanr(1 - d[0], 1 - d[1]).statistic)
    r_half = float(rel.mean())
    ceiling = {"split_half_rho": r_half, "spearman_brown": 2 * r_half / (1 + r_half),
               "max_rho_with_observed": float(np.sqrt(max(2 * r_half / (1 + r_half), 0)))}
    json.dump(ceiling, open(OUT / "reliability_ceiling.json", "w"), indent=1)
    print("надёжность доли неудач по форме:", {k: round(v, 3) for k, v in ceiling.items()})

    # ---- важность признаков (перестановочная, LightGBM, рост оценки Брайера на S_t) ----
    T = tests["test"]
    Ft = T.set_index("shape_id")
    base = brier(models["lgbm"].predict(Ft, T.level.to_numpy()), T.F.to_numpy())
    rng = np.random.default_rng(0)
    imp = []
    for f in FEATURES:
        deltas = []
        for _ in range(20):
            shuffled = Ft.copy()
            # перестановка по формам, а не по строкам: признак формы остаётся одинаковым для всех её контрольных точек
            uniq = Ft.index.unique()
            mapping = dict(zip(uniq, rng.permutation(Ft.loc[~Ft.index.duplicated(), f].to_numpy())))
            shuffled[f] = [mapping[s] for s in Ft.index]
            deltas.append(brier(models["lgbm"].predict(shuffled, T.level.to_numpy()), T.F.to_numpy()) - base)
        imp.append({"feature": f, "brier_increase": float(np.mean(deltas)), "std": float(np.std(deltas))})
    pd.DataFrame(imp).to_csv(OUT / "permutation_importance.csv", index=False)

    # ---- ранговая корреляция мер с долей неудач на последних контрольных точках ----
    last = lab[lab.timesteps == lab.groupby("run").timesteps.transform("max")]
    last = last[last.split.isin(["predictor", "test"])].groupby("shape_id").agg(F=("F", "mean"))
    last = last.join(shapes_df[FEATURES])
    sp = [{"feature": f, "spearman": spearmanr(last[f], last.F).statistic,
           "p": spearmanr(last[f], last.F).pvalue} for f in FEATURES]
    pd.DataFrame(sp).to_csv(OUT / "spearman_final.csv", index=False)
    print(pd.DataFrame(sp).round(4).to_string(index=False))

    # ---- модели для учебного плана: лучшая по CV, с уровнем и без ----
    kind = specs[best][0]
    level_model = models[best]  # обучена только на S_g; S_t остаётся нетронутым и для сравнения учебных планов
    static_model = make(kind, False, contours).fit(Ftr, train.level, train.k, train.n)
    with open(OUT / "curriculum_predictors.pkl", "wb") as f:
        pickle.dump({"level": PortablePredictor(level_model), "static": PortablePredictor(static_model), "kind": kind}, f)
    # проверка: переносимая версия даёт те же прогнозы
    T = tests["test"].set_index("shape_id")
    for name, m in (("level", level_model), ("static", static_model)):
        lv = tests["test"].level.to_numpy() if m.use_level else None
        d = np.abs(PortablePredictor(m).predict(T, lv) - m.predict(T, lv)).max()
        print(f"переносимая модель {name}: расхождение {d:.2e}")
    json.dump({"best_by_cv": best}, open(OUT / "choice.json", "w"))
    print("для учебного плана выбрана модель:", best)


if __name__ == "__main__":
    main()
