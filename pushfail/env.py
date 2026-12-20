"""Среда толкания объекта произвольной формы цилиндрическим толкателем в MuJoCo."""
from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from .shapes import resample_contour


@dataclass
class EnvConfig:
    height: float = 0.04          # высота призмы, м
    pusher_radius: float = 0.01
    timestep: float = 0.004
    substeps: int = 10            # шаг управления 0.04 с
    max_step: float = 0.006       # наибольшее смещение толкателя за шаг управления, м
    horizon: int = 150            # шагов управления в эпизоде
    goal_dist: tuple = (0.05, 0.15)
    goal_rot: float = np.pi / 4   # поворот цели равномерно в [-goal_rot, goal_rot]
    eps_pos: float = 0.025
    eps_rot: float = np.deg2rad(20)
    workspace: float = 0.45
    mass: tuple = (0.1, 0.5)
    mu_floor: tuple = (0.3, 0.7)
    mu_pusher: tuple = (0.2, 0.6)
    com_offset: float = 0.01      # наибольшее смещение центра масс, м
    start_gap: tuple = (0.01, 0.03)  # зазор толкатель-контур в начале эпизода, м
    n_obs_contour: int = 32


def _edges(v: np.ndarray):
    """Рёбра контура и квадраты их длин: для неподвижного контура считаются один раз."""
    ab = np.roll(v, -1, axis=0) - v
    return ab, np.einsum("ij,ij->i", ab, ab)


def _distance_to_polygon(p: np.ndarray, v: np.ndarray, edges=None) -> float:
    ab, ab2 = edges if edges is not None else _edges(v)
    t = np.minimum(np.maximum(np.einsum("ij,ij->i", p - v, ab) / ab2, 0), 1)
    d = v + t[:, None] * ab - p
    return float(np.sqrt((d * d).sum(axis=1).min()))


def _inside(p: np.ndarray, v: np.ndarray) -> bool:
    x, y = p
    xi, yi = v[:, 0], v[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
    return bool(np.sum(cond) % 2)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def draw_episode(vertices: np.ndarray, ep_seed: int, cfg: EnvConfig) -> dict:
    """Случайные величины эпизода в том же порядке, что и в PushEnv.reset, без построения модели.

    Нужны учебному плану по целям: по ним до запуска оценивается трудность эпизода.
    """
    rng = np.random.default_rng(ep_seed)
    m = rng.uniform(*cfg.mass)
    for _ in range(50):
        off = rng.uniform(-cfg.com_offset, cfg.com_offset, 2)
        if _inside(off, vertices):
            break
    mu_floor = rng.uniform(*cfg.mu_floor)
    mu_pusher = rng.uniform(*cfg.mu_pusher)
    rng.uniform(-np.pi, np.pi)                      # начальный угол объекта
    d = rng.uniform(*cfg.goal_dist)
    rng.uniform(-np.pi, np.pi)                      # направление сдвига цели
    rot = rng.uniform(-cfg.goal_rot, cfg.goal_rot)
    return {"goal_dist": d, "goal_rot": abs(rot), "mass": m, "mu_floor": mu_floor, "mu_pusher": mu_pusher}


def goal_failure(model: dict, feats: np.ndarray) -> np.ndarray:
    """Прогноз неудачи эпизода логистической моделью из goal_model.json; feats: (n, len(model['features']))."""
    z = (feats - np.asarray(model["mean"])) / np.asarray(model["std"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"])))


# Скомпилированные модели форм, общие для всех сред процесса. Эпизод работает с копией:
# копирование в десятки раз быстрее компиляции, а исходная модель не меняется.
_MODELS: dict = {}


def build_xml(shape, cfg: EnvConfig) -> str:
    h = cfg.height
    assets, geoms = [], []
    for i, piece in enumerate(shape.pieces):
        verts = np.concatenate([np.c_[piece, np.full(len(piece), -h / 2)], np.c_[piece, np.full(len(piece), h / 2)]])
        assets.append(f'<mesh name="p{i}" vertex="{" ".join(f"{x:.6f}" for x in verts.ravel())}"/>')
        geoms.append(f'<geom name="obj{i}" type="mesh" mesh="p{i}" contype="1" conaffinity="3" density="300" '
                     f'rgba="0.8 0.6 0.3 1"/>')
    return f"""
<mujoco model="push">
  <compiler angle="radian"/>
  <size memory="1M"/>
  <option timestep="{cfg.timestep}" integrator="implicitfast" cone="elliptic"/>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1" contype="1" conaffinity="1" priority="1" friction="0.5 0.005 0.0001"/>
    <body name="object" pos="0 0 {h / 2 + 1e-4}">
      <joint name="ox" type="slide" axis="1 0 0" damping="0.01"/>
      <joint name="oy" type="slide" axis="0 1 0" damping="0.01"/>
      <joint name="oz" type="slide" axis="0 0 1"/>
      <joint name="oth" type="hinge" axis="0 0 1" damping="0.0005"/>
      {''.join(geoms)}
    </body>
    <body name="pusher" mocap="true" pos="0.3 0 {h / 2}">
      <geom name="pusher" type="cylinder" size="{cfg.pusher_radius} {h / 2}" contype="2" conaffinity="0"
            priority="1" friction="0.4 0.005 0.0001" rgba="0.2 0.2 0.8 1"/>
    </body>
  </worldbody>
</mujoco>"""


class PushEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, shapes_path: str, shape_ids=None, cfg: EnvConfig | None = None, seed: int | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        with open(shapes_path, "rb") as f:
            shapes = pickle.load(f)
        self.shapes = {s.sid: s for s in shapes}
        self.shape_ids = np.array(sorted(self.shapes) if shape_ids is None else list(shape_ids))
        self.probs = None
        self.queue: list[tuple[int, int]] = []
        self.goal_cur = None
        self._shape_feats = None
        self._obs_contour = {}
        n_obs = 9 + 2 * self.cfg.n_obs_contour + 1
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.np_random_init = np.random.default_rng(seed)
        self._rng = self.np_random_init

    # ---- управление выбором форм (вызывается через env_method) ----
    def set_probs(self, probs):
        self.probs = None if probs is None else np.asarray(probs, dtype=np.float64)

    def set_shape_ids(self, ids):
        self.shape_ids = np.asarray(ids)
        self.probs = None

    def set_goal_curriculum(self, model, level, target=0.5, sigma=0.15, eta=0.2, k=16, shape_feats=None):
        """Учебный план по целям: из k случайных эпизодов выбирается эпизод с прогнозом неудачи около target."""
        self.goal_cur = None if model is None else dict(model=model, level=float(level), target=target,
                                                        sigma=sigma, eta=eta, k=k)
        if shape_feats is not None:
            self._shape_feats = shape_feats

    def _pick_goal_episode(self):
        gc = self.goal_cur
        cand = [(int(self._rng.choice(self.shape_ids, p=self.probs)), int(self._rng.integers(2**31))) for _ in range(gc["k"])]
        if self._rng.random() < gc["eta"]:
            return cand[0]
        rows = []
        for sid, s in cand:
            e = draw_episode(self.shapes[sid].vertices, s, self.cfg)
            f = {"level": gc["level"], **e, **self._shape_feats[sid]}
            rows.append([f[n] for n in gc["model"]["base"]])
        x = np.asarray(rows, dtype=np.float64)
        lv = x[:, :1]
        g = goal_failure(gc["model"], np.hstack([x, x[:, 1:] * lv]))
        w = np.exp(-((g - gc["target"]) ** 2) / (2 * gc["sigma"] ** 2)) + 1e-12
        return cand[int(self._rng.choice(len(cand), p=w / w.sum()))]

    def set_queue(self, queue):
        """Очередь эпизодов (shape_id, seed) для детерминированного сбора данных."""
        self.queue = list(queue)

    # ---- модель ----
    def _model(self, sid):
        key = (sid, self.cfg.height, self.cfg.pusher_radius, self.cfg.timestep)
        if key not in _MODELS:
            model = mujoco.MjModel.from_xml_string(build_xml(self.shapes[sid], self.cfg))
            base = (model.body_mass[1].copy(), model.body_inertia[1].copy(), model.body_ipos[1].copy())
            _MODELS[key] = (model, base, _edges(self.shapes[sid].vertices))
        model, base, self._shape_edges = _MODELS[key]
        return copy.copy(model), base

    def _contour_obs(self, sid):
        if sid not in self._obs_contour:
            self._obs_contour[sid] = resample_contour(self.shapes[sid].vertices, self.cfg.n_obs_contour).astype(np.float32)
        return self._obs_contour[sid]

    # ---- эпизод ----
    def reset(self, *, seed=None, options=None):
        if options and "shape_id" in options:
            sid, ep_seed = options["shape_id"], options.get("episode_seed", seed)
        elif self.queue:
            sid, ep_seed = self.queue.pop(0)
        elif self.goal_cur is not None:
            sid, ep_seed = self._pick_goal_episode()
        else:
            sid = int(self._rng.choice(self.shape_ids, p=self.probs))
            ep_seed = int(self._rng.integers(2**31))
        rng = np.random.default_rng(ep_seed)
        self.sid, self.episode_seed = int(sid), int(ep_seed)
        cfg = self.cfg
        shape = self.shapes[self.sid]
        self.model, (m0, I0, ip0) = self._model(self.sid)
        self.data = mujoco.MjData(self.model)
        model, data = self.model, self.data

        # физические параметры
        m = rng.uniform(*cfg.mass)
        model.body_mass[1] = m
        model.body_inertia[1] = I0 * (m / m0)
        for _ in range(50):
            off = rng.uniform(-cfg.com_offset, cfg.com_offset, 2)
            if _inside(off, shape.vertices):
                break
        else:
            off = np.zeros(2)
        model.body_ipos[1] = ip0 + np.array([off[0], off[1], 0.0])
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        pusher = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pusher")
        model.geom_friction[floor, 0] = rng.uniform(*cfg.mu_floor)
        model.geom_friction[pusher, 0] = rng.uniform(*cfg.mu_pusher)
        self.params = {"mass": m, "com_x": off[0], "com_y": off[1],
                       "mu_floor": float(model.geom_friction[floor, 0]), "mu_pusher": float(model.geom_friction[pusher, 0])}

        # начальная поза, цель, толкатель
        mujoco.mj_resetData(model, data)
        th0 = rng.uniform(-np.pi, np.pi)
        data.qpos[:] = [0.0, 0.0, 0.0, th0]
        d = rng.uniform(*cfg.goal_dist)
        phi = rng.uniform(-np.pi, np.pi)
        self.goal = np.array([d * np.cos(phi), d * np.sin(phi), wrap(th0 + rng.uniform(-cfg.goal_rot, cfg.goal_rot))])
        R = np.array([[np.cos(th0), -np.sin(th0)], [np.sin(th0), np.cos(th0)]])
        world_verts = shape.vertices @ R.T
        # толкатель стартует в 1-3 см от контура со случайной стороны
        world_edges = _edges(world_verts)
        for _ in range(200):
            ang = rng.uniform(-np.pi, np.pi)
            p = np.array([np.cos(ang), np.sin(ang)]) * rng.uniform(0.02, 0.14)
            if _inside(p, world_verts):
                continue
            gap = _distance_to_polygon(p, world_verts, world_edges) - cfg.pusher_radius
            if cfg.start_gap[0] <= gap <= cfg.start_gap[1]:
                break
        data.mocap_pos[0] = [p[0], p[1], cfg.height / 2]
        mujoco.mj_forward(model, data)
        for _ in range(25):   # дать объекту лечь на стол
            mujoco.mj_step(model, data)
        self.t = 0
        self.ep_return = 0.0
        self.d_prev = self._goal_distance()
        self.a_prev = self._approach()
        return self._obs(), {"shape_id": self.sid}

    def _pose(self):
        q = self.data.qpos
        return np.array([q[0], q[1], wrap(q[3])])

    def _errors(self):
        x, y, th = self._pose()
        return float(np.hypot(self.goal[0] - x, self.goal[1] - y)), float(abs(wrap(self.goal[2] - th)))

    def _goal_distance(self):
        ep, er = self._errors()
        return ep / 0.1 + er / (np.pi / 2)

    def _approach(self):
        return max(_distance_to_polygon(self._pusher_local(), self.shapes[self.sid].vertices, self._shape_edges) - self.cfg.pusher_radius, 0.0)

    def _pusher_local(self):
        x, y, th = self._pose()
        c, s = np.cos(th), np.sin(th)
        dp = self.data.mocap_pos[0, :2] - np.array([x, y])
        return np.array([c * dp[0] + s * dp[1], -s * dp[0] + c * dp[1]])

    def _obs(self):
        x, y, th = self._pose()
        c, s = np.cos(th), np.sin(th)
        dg = self.goal[:2] - np.array([x, y])
        g_local = np.array([c * dg[0] + s * dg[1], -s * dg[0] + c * dg[1]])
        dth = wrap(self.goal[2] - th)
        v = self.data.qvel
        v_local = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
        obs = np.concatenate([
            g_local / 0.2, [np.sin(dth), np.cos(dth)], self._pusher_local() / 0.1,
            v_local / 0.2, [v[3] / 3.0],
            (self._contour_obs(self.sid) / 0.06).ravel(),
            [self.t / self.cfg.horizon],
        ])
        return obs.astype(np.float32)

    def step(self, action):
        cfg = self.cfg
        # действие задано в системе координат объекта, как и наблюдение
        a_local = np.clip(np.asarray(action, dtype=np.float64), -1, 1) * cfg.max_step
        th = self._pose()[2]
        c, s = np.cos(th), np.sin(th)
        a = np.array([c * a_local[0] - s * a_local[1], s * a_local[0] + c * a_local[1]])
        start = self.data.mocap_pos[0, :2].copy()
        for k in range(cfg.substeps):
            self.data.mocap_pos[0, :2] = start + a * (k + 1) / cfg.substeps
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        ep, er = self._errors()
        d = ep / 0.1 + er / (np.pi / 2)
        a = self._approach()
        success = ep <= cfg.eps_pos and er <= cfg.eps_rot
        x, y, _ = self._pose()
        out = max(abs(x), abs(y)) > cfg.workspace or max(abs(self.data.mocap_pos[0, :2])) > cfg.workspace + 0.1
        # потенциальная форма награды: сближение объекта с целью и толкателя с объектом, штраф за время
        reward = 5.0 * (self.d_prev - d) + 2.0 * (self.a_prev - a) / 0.1 - 0.01 + (10.0 if success else 0.0)
        self.d_prev, self.a_prev = d, a
        self.ep_return += reward
        terminated = bool(success or out)
        truncated = self.t >= cfg.horizon
        info = {"shape_id": self.sid}
        if terminated or truncated:
            info["episode_result"] = {"shape_id": self.sid, "episode_seed": self.episode_seed,
                                      "success": bool(success), "pos_err": ep, "rot_err": er,
                                      "steps": self.t, "return": self.ep_return, **self.params}
        return self._obs(), float(reward), terminated, truncated, info
