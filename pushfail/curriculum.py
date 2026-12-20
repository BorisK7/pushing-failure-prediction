"""Распределения выбора форм при обучении: случайное, PLR, прогноз без уровня и с уровнем."""
from __future__ import annotations

import numpy as np

from .predictor import FailurePredictor


class UniformSampler:
    name = "uniform"

    def __init__(self, shape_ids):
        self.ids = np.asarray(shape_ids)

    def probs(self, level: float):
        return None  # среда выбирает равномерно

    def update(self, episodes):
        pass


class PredictorSampler:
    """Вес формы exp(-(g - p*)^2 / 2 sigma^2), смесь с равномерным распределением (формулы 6-7 статьи)."""

    def __init__(self, shape_ids, predictor: FailurePredictor, features, use_level=True,
                 target=0.5, sigma=0.15, eta=0.2):
        self.ids = np.asarray(shape_ids)
        self.pred = predictor
        self.X = features.loc[self.ids]
        self.use_level = use_level
        self.target, self.sigma, self.eta = target, sigma, eta
        self.name = "predictor_level" if use_level else "predictor_static"

    def probs(self, level: float):
        g = self.pred.predict(self.X, level if self.use_level else None)
        w = np.exp(-((g - self.target) ** 2) / (2 * self.sigma ** 2))
        p = (1 - self.eta) * w / w.sum() + self.eta / len(w)
        return p / p.sum()

    def update(self, episodes):
        pass


class PLRSampler:
    """Prioritized Level Replay (Jiang et al., 2021): ранговая приоритизация по средней |GAE|,
    поправка на давность и доля новых форм, пока не все формы опробованы."""
    name = "plr"

    def __init__(self, shape_ids, beta=0.1, rho=0.1, replay_prob=0.5):
        self.ids = np.asarray(shape_ids)
        self.index = {int(s): i for i, s in enumerate(self.ids)}
        self.score = np.zeros(len(self.ids))
        self.seen = np.zeros(len(self.ids), dtype=bool)
        self.last = np.zeros(len(self.ids))
        self.clock = 0
        self.beta, self.rho, self.replay_prob = beta, rho, replay_prob

    def update(self, episodes):
        """episodes: список (shape_id, score), score = средняя |GAE| на отрезке эпизода."""
        for sid, sc in episodes:
            i = self.index[int(sid)]
            self.score[i] = sc
            self.seen[i] = True
            self.clock += 1
            self.last[i] = self.clock

    def probs(self, level: float):
        n = len(self.ids)
        if not self.seen.any():
            return None
        seen = np.where(self.seen)[0]
        ranks = np.empty(len(seen))
        ranks[np.argsort(-self.score[seen])] = np.arange(1, len(seen) + 1)
        h = (1.0 / ranks) ** (1.0 / self.beta)
        ps = h / h.sum()
        stale = self.clock - self.last[seen]
        pc = stale / stale.sum() if stale.sum() > 0 else np.full(len(seen), 1 / len(seen))
        replay = np.zeros(n)
        replay[seen] = (1 - self.rho) * ps + self.rho * pc
        unseen = ~self.seen
        if unseen.any():
            fresh = unseen / unseen.sum()
            p = self.replay_prob * replay + (1 - self.replay_prob) * fresh
        else:
            p = replay
        return p / p.sum()


class GoalSampler:
    """Учебный план по целям: формы равновероятны, эпизод (форма, цель, физика) выбирается
    по прогнозу неудачи goal_model около 50% при текущем уровне политики."""
    name = "goal"

    def __init__(self, shape_ids, goal_model: dict, shapes_df):
        self.ids = np.asarray(shape_ids)
        self.goal_model = goal_model
        cols = [c for c in goal_model["base"] if c in shapes_df.columns]
        self.shape_feats = {int(s): {c: float(shapes_df.loc[s, c]) for c in cols} for s in self.ids}

    def probs(self, level: float):
        return None

    def update(self, episodes):
        pass
