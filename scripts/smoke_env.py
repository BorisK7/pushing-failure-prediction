"""Проверка среды на синтетических формах: физика, скорость, разбиение на выпуклые части."""
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pushfail.env import PushEnv  # noqa: E402
from pushfail.shapes import Shape, convex_pieces, geometric_features, normalize  # noqa: E402

polys = {
    "square": Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
    "L": Polygon([(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]),
    "U": Polygon([(0, 0), (3, 0), (3, 2), (2, 2), (2, 1), (1, 1), (1, 2), (0, 2)]),
    "disc": Point(0, 0).buffer(1, 32),
    "star": Polygon([(np.cos(a) * (1 if i % 2 == 0 else 0.45), np.sin(a) * (1 if i % 2 == 0 else 0.45))
                     for i, a in enumerate(np.linspace(0, 2 * np.pi, 10, endpoint=False))]),
}
shapes = []
for i, (name, p) in enumerate(polys.items()):
    q = normalize(p)
    v = np.asarray(q.exterior.coords)[:-1]
    s = Shape(i, name, "synthetic", -1, -1, v, convex_pieces(q), geometric_features(q, -1))
    shapes.append(s)
    print(f"{name:6s} вершин={len(v):2d} частей={len(s.pieces)} площадь частей/контур="
          f"{sum(Polygon(pc).area for pc in s.pieces) / q.area:.4f} "
          + " ".join(f"{k}={val:.3f}" for k, val in s.features.items() if k != "egad_complexity"))

path = Path(tempfile.gettempdir()) / "synthetic_shapes.pkl"
pickle.dump(shapes, open(path, "wb"))
env = PushEnv(str(path), seed=0)

# 1) объект лежит неподвижно без толкания
obs, info = env.reset(options={"shape_id": 1, "episode_seed": 1})
z0, p0 = env.data.qpos[2], env._pose()
for _ in range(50):
    env.step(np.zeros(2))
print(f"покой: смещение {np.linalg.norm(env._pose()[:2] - p0[:2]) * 1000:.2f} мм, z={env.data.qpos[2] * 1000:.2f} мм "
      f"(старт {z0 * 1000:.2f})")

# 2) толкатель упирается в объект и двигает его
obs, info = env.reset(options={"shape_id": 0, "episode_seed": 2})
pp = env._pusher_local()
direction = -pp / np.linalg.norm(pp)
th = env._pose()[2]
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
start = env._pose().copy()
for _ in range(60):
    env.step(direction)  # действие в системе координат объекта
moved = env._pose() - start
print(f"толкание: объект сдвинут на {np.linalg.norm(moved[:2]) * 100:.1f} см, поворот {np.degrees(moved[2]):.1f} град")

# 3) скорость: случайные действия
t0, steps = time.time(), 0
for ep in range(20):
    env.reset()
    done = False
    while not done:
        _, _, term, trunc, info = env.step(env.action_space.sample())
        steps += 1
        done = term or trunc
dt = time.time() - t0
print(f"скорость: {steps / dt:.0f} шагов управления/с на одно ядро ({steps} шагов, {dt:.1f} с)")
print("пример результата эпизода:", info["episode_result"])
