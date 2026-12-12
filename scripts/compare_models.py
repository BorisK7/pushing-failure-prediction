"""Значимость отличий моделей прогноза от одиночных мер: бутстрэп по формам (1000 повторов, интервал 95%).

Пишет results/predictor/model_comparison.csv. Отрицательная разность оценки Брайера и положительная
разность rho означают, что модель лучше одиночной меры.
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import fit_predictors as fp


def matrices(d):
    return (d.pivot(index="ck", columns="shape_id", values="g").to_numpy(),
            d.pivot(index="ck", columns="shape_id", values="F").to_numpy())


def rho(g, F):
    a, b = rankdata(g, axis=1), rankdata(F, axis=1)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return float(((a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))).mean())


def brier(g, F):
    return float(((g - F) ** 2).mean())


def main():
    df = pd.read_csv(fp.ROOT / "data" / "shapes.csv").set_index("sid", drop=False)
    shapes = {s.sid: s for s in pickle.load(open(fp.ROOT / "data" / "shapes.pkl", "rb"))}
    contours = {k: fp.principal_frame(fp.resample_contour(s.vertices, 128)) for k, s in shapes.items()}
    lab = fp.labels(pd.read_csv(fp.ROOT / "results" / "labels" / "episodes.csv.gz"))
    lab = lab.join(df[fp.FEATURES + ["split"]], on="shape_id")
    tr = lab[lab.split == "predictor"].reset_index(drop=True)
    models = {"logreg": ("logreg", None), "lgbm": ("lgbm", None), "pointnet": ("pointnet", None)}
    singles = {fp.NAMES[f]: ("logreg", [f]) for f in fp.FEATURES}
    specs = {**models, **singles, "только уровень c": ("logreg", [])}
    fitted = {n: fp.make(k, True, contours, f).fit(tr.set_index("shape_id"), tr.level, tr.k, tr.n)
              for n, (k, f) in specs.items()}
    rows = []
    for split in ("test", "eval"):
        T = lab[lab.split == split].reset_index(drop=True)
        ck = T.run + "_" + T.timesteps.astype(str)
        M = {n: matrices(T.assign(g=m.predict(T.set_index("shape_id"), T.level.to_numpy()), ck=ck))
             for n, m in fitted.items()}
        n_shapes = M["logreg"][0].shape[1]
        picks = np.random.default_rng(0).integers(0, n_shapes, (1000, n_shapes))
        for a in models:
            for b in [*singles, "только уровень c"]:
                (ga, Fa), (gb, Fb) = M[a], M[b]
                db = [100 * (brier(ga[:, i], Fa[:, i]) / brier(gb[:, i], Fb[:, i]) - 1) for i in picks]
                row = {"set": split, "model": a, "baseline": b,
                       "brier_diff_pct": 100 * (brier(ga, Fa) / brier(gb, Fb) - 1),
                       "brier_lo": np.percentile(db, 2.5), "brier_hi": np.percentile(db, 97.5)}
                if b != "только уровень c":   # внутри контрольной точки прогноз по уровню постоянен
                    dr = [rho(ga[:, i], Fa[:, i]) - rho(gb[:, i], Fb[:, i]) for i in picks]
                    row |= {"rho_diff": rho(ga, Fa) - rho(gb, Fb),
                            "rho_lo": np.percentile(dr, 2.5), "rho_hi": np.percentile(dr, 97.5)}
                rows.append(row)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(fp.OUT / "model_comparison.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
