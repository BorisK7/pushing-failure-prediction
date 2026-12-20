"""Модель неудачи эпизода с учётом цели (h_psi) для учебного плана по целям.

Цель и физические параметры каждого эпизода восстанавливаются из начального значения
генератора (draw_episode), затем логистическая регрессия обучается на эпизодах форм S_g
по уровню политики, повороту и сдвигу цели, четырём признакам формы и их произведениям с уровнем.
Результат: data/goal_model.json; качество печатается на эпизодах S_t.

Запуск: python scripts/fit_goal_model.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pushfail.env import EnvConfig, PushEnv, draw_episode, goal_failure  # noqa: E402

SF = ["deficit", "inertia_ratio", "elongation", "n_concavities"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = EnvConfig(eps_pos=0.03, eps_rot=0.4363, goal_dist=(0.05, 0.12))
    env = PushEnv(str(ROOT / "data" / "shapes.pkl"), cfg=cfg)

    # проверка: draw_episode повторяет случайные величины PushEnv.reset
    rng = np.random.default_rng(1)
    bad = 0
    for _ in range(300):
        sid = int(rng.choice(list(env.shapes)))
        s = int(rng.integers(2**31))
        env.reset(options={"shape_id": sid, "episode_seed": s})
        e = draw_episode(env.shapes[sid].vertices, s, cfg)
        ok = (np.isclose(e["mass"], env.params["mass"]) and np.isclose(e["mu_floor"], env.params["mu_floor"])
              and np.isclose(e["goal_dist"], np.hypot(*env.goal[:2])))
        bad += not ok
    print("несовпадений draw_episode с reset:", bad, "из 300")

    ep = pd.read_csv(ROOT / "results" / "labels" / "episodes.csv.gz")
    sh = pd.read_csv(ROOT / "data" / "shapes.csv").set_index("sid")
    t = time.time()
    G = np.array([[(d := draw_episode(env.shapes[a].vertices, b, cfg))["goal_rot"], d["goal_dist"]]
                  for a, b in zip(ep.shape_id, ep.episode_seed)])
    print("цели восстановлены за %.0f с" % (time.time() - t))
    ep["goal_rot"], ep["goal_dist"] = G[:, 0], G[:, 1]
    ep = ep.join(sh[SF + ["split"]], on="shape_id")
    ep["fail"] = 1 - ep.success

    base = ["level", "goal_rot", "goal_dist"] + SF

    def X(d):
        x = d[base].to_numpy(float)
        return np.hstack([x, x[:, 1:] * x[:, :1]])

    tr, te = ep[ep.split == "predictor"], ep[ep.split == "test"]
    Xt = X(tr)
    mu, sd = Xt.mean(0), Xt.std(0)
    m = LogisticRegression(max_iter=3000, C=1.0).fit((Xt - mu) / sd, tr.fail)
    p = m.predict_proba((X(te) - mu) / sd)[:, 1]
    te = te.assign(p=p, ck=te.run + "_" + te.timesteps.astype(str))
    au = np.mean([roc_auc_score(d.fail, d.p) for _, d in te.groupby("ck") if d.fail.nunique() > 1])
    print("S_t: ROC-AUC общий %.3f, внутри контрольной точки %.3f, Брайер %.4f"
          % (roc_auc_score(te.fail, te.p), au, ((te.p - te.fail) ** 2).mean()))

    mdl = {"base": base, "features": base + [b + "*level" for b in base[1:]],
           "mean": mu.tolist(), "std": sd.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
           "train": "S_g, 3 базовые политики, все контрольные точки",
           "cfg": {"eps_pos": 0.03, "eps_rot": 0.4363, "goal_dist": [0.05, 0.12]}}
    json.dump(mdl, open(ROOT / "data" / "goal_model.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("проверка формулы:", np.abs(goal_failure(mdl, X(te.head(1000))) - te.p.values[:1000]).max())


if __name__ == "__main__":
    main()
