"""Готовит формы EGAD: контур, выпуклые части, признаки, разбиение на множества.

Результат: data/shapes.pkl (список Shape) и data/shapes.csv (признаки и множество).
"""
import argparse
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pushfail.shapes import load_shape  # noqa: E402


def _load(args):
    path, sid, source = args
    try:
        return load_shape(Path(path), sid, source)
    except Exception as e:  # битые модели пропускаем, но сообщаем
        print(f"skip {path}: {e}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="для отладки: взять первые N моделей")
    args = ap.parse_args()
    data = Path(args.data)
    train = sorted((data / "egad_train").rglob("*.obj"))
    evals = sorted((data / "egad_eval").rglob("*.obj"))
    if args.limit:
        train = train[: args.limit]
    jobs = [(str(p), i, "egad_train") for i, p in enumerate(train)]
    jobs += [(str(p), len(train) + i, "egad_eval") for i, p in enumerate(evals)]
    with ProcessPoolExecutor(args.workers) as ex:
        shapes = [s for s in ex.map(_load, jobs, chunksize=8) if s is not None]

    # разбиение обучающей части EGAD по ячейкам сетки: 50% политика, 30% прогноз, 20% проверка
    rng = np.random.default_rng(args.seed)
    split = {}
    cells = {}
    for s in shapes:
        if s.source == "egad_train":
            cells.setdefault((s.egad_difficulty, s.egad_complexity), []).append(s.sid)
        else:
            split[s.sid] = "eval"
    for ids in cells.values():
        ids = list(rng.permutation(ids))
        for k, sid in enumerate(ids):
            r = (k + rng.random()) / len(ids)
            split[sid] = "policy" if r < 0.5 else ("predictor" if r < 0.8 else "test")

    rows = []
    for s in shapes:
        rows.append({"sid": s.sid, "name": s.name, "source": s.source, "split": split[s.sid],
                     "egad_difficulty": s.egad_difficulty, "n_vertices": len(s.vertices),
                     "n_pieces": len(s.pieces), **s.features})
    df = pd.DataFrame(rows)
    with open(data / "shapes.pkl", "wb") as f:
        pickle.dump(shapes, f)
    df.to_csv(data / "shapes.csv", index=False)
    print(df.groupby("split").size())
    print(df[["deficit", "elongation", "n_concavities", "inertia_ratio", "egad_complexity", "n_pieces"]].describe().round(3))


if __name__ == "__main__":
    main()
