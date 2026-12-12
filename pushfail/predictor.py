"""Модели прогноза вероятности неудачи g(x(s), c).

Все модели обучаются на биномиальных метках (k неудач из N) через взвешенные строки
y=1 с весом k и y=0 с весом N-k, что эквивалентно формуле (5) статьи.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["deficit", "elongation", "n_concavities", "inertia_ratio", "egad_complexity"]


def binomial_rows(X: np.ndarray, k: np.ndarray, n: np.ndarray):
    Xr = np.vstack([X, X])
    y = np.r_[np.ones(len(X)), np.zeros(len(X))]
    w = np.r_[k, n - k].astype(float)
    keep = w > 0
    return Xr[keep], y[keep], w[keep]


class FailurePredictor:
    """Общий интерфейс: fit(feat_df, level, k, n) и predict(feat_df, level)."""

    def __init__(self, kind: str, features=None, use_level=True, contours=None, seed=0):
        self.kind = kind
        self.features = list(FEATURES if features is None else features)
        self.use_level = use_level
        self.contours = contours  # dict sid -> (K, 2), только для pointnet
        self.seed = seed

    # ---- матрица признаков ----
    def _design(self, F: pd.DataFrame, level):
        X = F[self.features].to_numpy(dtype=float)
        if not self.use_level:
            return X
        c = np.broadcast_to(np.asarray(level, dtype=float), (len(F),)).reshape(-1, 1)
        if self.kind == "logreg":
            return np.hstack([X, c, X * c])
        return np.hstack([X, c])

    def fit(self, F: pd.DataFrame, level, k, n):
        k, n = np.asarray(k, float), np.asarray(n, float)
        if self.kind == "pointnet":
            return self._fit_pointnet(F, level, k, n)
        X = self._design(F, level)
        Xr, y, w = binomial_rows(X, k, n)
        if self.kind == "logreg":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            self.model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            self.model.fit(Xr, y, logisticregression__sample_weight=w)
        elif self.kind == "lgbm":
            import lightgbm as lgb
            self.model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                            min_child_samples=40, subsample=0.8, subsample_freq=1,
                                            colsample_bytree=0.9, reg_lambda=1.0, random_state=self.seed,
                                            verbose=-1)
            self.model.fit(Xr, y, sample_weight=w)
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, F: pd.DataFrame, level=None) -> np.ndarray:
        if self.kind == "pointnet":
            return self._predict_pointnet(F, level)
        return self.model.predict_proba(self._design(F, level))[:, 1]

    # ---- нейросеть по точкам контура ----
    def _tensors(self, F, level):
        import torch
        pts = np.stack([self.contours[int(s)] for s in F.index]) / 0.06
        c = np.broadcast_to(np.asarray(level if self.use_level else 0.0, float), (len(F),))
        return torch.tensor(pts, dtype=torch.float32), torch.tensor(c, dtype=torch.float32).reshape(-1, 1)

    def _fit_pointnet(self, F, level, k, n, epochs=60):
        import torch
        torch.manual_seed(self.seed)
        self.net = _PointNet(self.use_level)
        P, C = self._tensors(F, level)
        K, N = torch.tensor(k, dtype=torch.float32), torch.tensor(n, dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(epochs):
            for idx in torch.randperm(len(P)).split(256):
                p = P[idx] * torch.sign(torch.rand(len(idx), 1, 2) - 0.5)  # отражения: знак главных осей произволен
                logit = self.net(p, C[idx]).squeeze(1)
                loss = -(K[idx] * torch.nn.functional.logsigmoid(logit)
                         + (N[idx] - K[idx]) * torch.nn.functional.logsigmoid(-logit)).sum() / N[idx].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def _predict_pointnet(self, F, level):
        import torch
        P, C = self._tensors(F, level)
        with torch.no_grad():
            out = 0
            for sx in (1, -1):
                for sy in (1, -1):
                    out = out + torch.sigmoid(self.net(P * torch.tensor([sx, sy]), C))
        return (out / 4).squeeze(1).numpy()


try:
    import torch
    import torch.nn as nn

    class _PointNet(nn.Module):
        """Общая для всех точек сеть, максимум по точкам, затем голова с уровнем c."""

        def __init__(self, use_level):
            super().__init__()
            self.use_level = use_level
            self.point = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(128 + (1 if use_level else 0), 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, pts, c):
            z = self.point(pts).max(dim=1).values
            if self.use_level:
                z = torch.cat([z, c], dim=1)
            return self.head(z)
except ImportError:  # в рабочих процессах прогона torch не нужен
    _PointNet = None


def brier(g, F_hat):
    return float(np.mean((g - F_hat) ** 2))


def ece(g, F_hat, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(g, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(g[m].mean() - F_hat[m].mean())
    return float(total)


class PortablePredictor:
    """Модель прогноза без зависимости от версий scikit-learn/torch: только numpy и текст модели LightGBM.

    Нужна, чтобы обученный локально прогноз можно было загрузить в Kaggle для учебного плана.
    """

    def __init__(self, fp: FailurePredictor):
        self.kind, self.features, self.use_level = fp.kind, fp.features, fp.use_level
        if fp.kind == "logreg":
            sc, lr = fp.model.named_steps["standardscaler"], fp.model.named_steps["logisticregression"]
            self.params = {"mean": sc.mean_, "scale": sc.scale_, "coef": lr.coef_[0], "b": float(lr.intercept_[0])}
        elif fp.kind == "lgbm":
            self.params = {"model": fp.model.booster_.model_to_string()}
        elif fp.kind == "pointnet":
            self.params = {k: v.detach().cpu().numpy() for k, v in fp.net.state_dict().items()}
            self.contours = fp.contours
        else:
            raise ValueError(fp.kind)
        self._booster = None

    def _design(self, F, level):
        return FailurePredictor._design(self, F, level)

    def predict(self, F: pd.DataFrame, level=None) -> np.ndarray:
        if self.kind == "logreg":
            z = (self._design(F, level) - self.params["mean"]) / self.params["scale"]
            return 1 / (1 + np.exp(-(z @ self.params["coef"] + self.params["b"])))
        if self.kind == "lgbm":
            if self._booster is None:
                import lightgbm as lgb
                self._booster = lgb.Booster(model_str=self.params["model"])
            return self._booster.predict(self._design(F, level))
        P = np.stack([self.contours[int(s)] for s in F.index]) / 0.06
        c = np.broadcast_to(np.asarray(level if self.use_level else 0.0, float), (len(F),)).reshape(-1, 1)
        w = self.params
        relu = lambda x: np.maximum(x, 0)
        out = 0
        for sx in (1, -1):
            for sy in (1, -1):
                h = relu(relu((P * [sx, sy]) @ w["point.0.weight"].T + w["point.0.bias"]) @ w["point.2.weight"].T + w["point.2.bias"])
                z = h.max(axis=1)
                if self.use_level:
                    z = np.hstack([z, c])
                logit = relu(z @ w["head.0.weight"].T + w["head.0.bias"]) @ w["head.2.weight"].T + w["head.2.bias"]
                out = out + 1 / (1 + np.exp(-logit))
        return (out / 4)[:, 0]
