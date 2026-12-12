"""Параллельный прогон политики по списку эпизодов (форма, зерно) без torch в рабочих процессах."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_ENV = None


def export_policy(model) -> dict:
    """Веса детерминированной части политики SB3 (среднее гауссова распределения) в numpy."""
    layers = []
    for m in list(model.policy.mlp_extractor.policy_net) + [model.policy.action_net]:
        if hasattr(m, "weight"):
            layers.append((m.weight.detach().cpu().numpy().astype(np.float64), m.bias.detach().cpu().numpy().astype(np.float64)))
    return {"layers": layers, "activation": "tanh"}


def policy_act(weights: dict, obs: np.ndarray) -> np.ndarray:
    x = obs.astype(np.float64)
    layers = weights["layers"]
    for i, (W, b) in enumerate(layers):
        x = W @ x + b
        if i < len(layers) - 1:
            x = np.tanh(x)
    return np.clip(x, -1, 1)


def _init(shapes_path, cfg):
    global _ENV
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from .env import PushEnv
    _ENV = PushEnv(shapes_path, cfg=cfg)


def _run_chunk(args):
    weights, episodes = args
    out = []
    for sid, seed in episodes:
        obs, _ = _ENV.reset(options={"shape_id": int(sid), "episode_seed": int(seed)})
        while True:
            obs, _, term, trunc, info = _ENV.step(policy_act(weights, obs))
            if term or trunc:
                out.append(info["episode_result"])
                break
    return out


class Evaluator:
    """Пул процессов, в каждом своя среда; держится открытым между вызовами."""

    def __init__(self, shapes_path: str, cfg=None, workers: int = 18):
        self.pool = ProcessPoolExecutor(workers, initializer=_init, initargs=(shapes_path, cfg))
        self.workers = workers

    def run(self, weights: dict, episodes: list[tuple[int, int]], chunk: int = 16) -> list[dict]:
        chunks = [episodes[i:i + chunk] for i in range(0, len(episodes), chunk)]
        results = []
        for part in self.pool.map(_run_chunk, [(weights, c) for c in chunks]):
            results.extend(part)
        return results

    def close(self):
        self.pool.shutdown()
