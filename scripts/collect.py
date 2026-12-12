"""Сбор меток: доли неудач контрольных точек базовых политик на формах S_g и S_t.

Для каждой контрольной точки каждая форма прогоняется N раз с одинаковыми зёрнами эпизодов
(парные условия для всех контрольных точек). Результат: results/labels/episodes.csv.gz.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pushfail.env import EnvConfig  # noqa: E402
from pushfail.rollout import Evaluator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None, help="папки базовых запусков (по умолчанию uniform_s*)")
    ap.add_argument("--n-pred", type=int, default=16, help="эпизодов на форму из S_g")
    ap.add_argument("--n-test", type=int, default=40, help="эпизодов на форму из S_t и оценочного набора")
    ap.add_argument("--workers", type=int, default=19)
    ap.add_argument("--stride", type=int, default=1, help="брать каждую k-ю контрольную точку")
    ap.add_argument("--env", default="{}", help="переопределение EnvConfig в JSON, как в train.py")
    ap.add_argument("--out", default=str(ROOT / "results" / "labels"))
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "shapes.csv")
    if args.runs:  # шаблоны раскрываются рекурсивно: в Kaggle входы монтируются на разной глубине
        import glob
        runs = sorted({Path(p) for pat in args.runs for p in glob.glob(pat, recursive=True) if (Path(p) / "checkpoints").is_dir()})
    else:
        runs = sorted((ROOT / "results" / "runs").glob("uniform_s*"))
    print("запуски:", [str(r) for r in runs], flush=True)
    if not runs:
        raise SystemExit("не найдено ни одного запуска с контрольными точками")
    episodes = []
    for _, r in df.iterrows():
        if r.split == "predictor":
            episodes += [(int(r.sid), 50_000_000 + 1_000 * int(r.sid) + j) for j in range(args.n_pred)]
        elif r.split in ("test", "eval"):
            episodes += [(int(r.sid), 50_000_000 + 1_000 * int(r.sid) + j) for j in range(args.n_test)]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    over = json.loads(args.env)
    for k in ("goal_dist", "mass", "mu_floor", "mu_pusher", "start_gap"):
        if k in over:
            over[k] = tuple(over[k])
    ev = Evaluator(str(ROOT / "data" / "shapes.pkl"), cfg=EnvConfig(**over), workers=args.workers)
    frames = []
    for run in runs:
        cks = sorted((run / "checkpoints").glob("step_*.pkl"))
        cks = [c for i, c in enumerate(cks) if i % args.stride == 0 or i == len(cks) - 1]
        for ck in cks:
            out = out_dir / f"{run.name}__{ck.stem}.csv.gz"
            if out.exists():
                frames.append(pd.read_csv(out))
                continue
            with open(ck, "rb") as f:
                c = pickle.load(f)
            if c["timesteps"] == 0:
                continue
            t0 = time.time()
            res = pd.DataFrame(ev.run(c["weights"], episodes, chunk=32))
            res["run"], res["timesteps"], res["level"] = run.name, c["timesteps"], c["level"]
            res.to_csv(out, index=False)
            frames.append(res)
            print(f"{run.name} {ck.stem} level={c['level']:.3f} fail={1 - res.success.mean():.3f} "
                  f"{len(res)} эп. за {time.time() - t0:.0f} с", flush=True)
    ev.close()
    pd.concat(frames).to_csv(out_dir / "episodes.csv.gz", index=False)


if __name__ == "__main__":
    main()
