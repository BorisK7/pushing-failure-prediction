"""Обучение политики толкания PPO с выбранным способом выбора форм.

Каждые --eval-every шагов: уровень c (доля успехов на проверочном наборе V из S_pi),
доля успехов на подмножестве S_t, контрольная точка с весами политики.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pushfail.curriculum import GoalSampler, PLRSampler, PredictorSampler, UniformSampler  # noqa: E402
from pushfail.env import EnvConfig, PushEnv  # noqa: E402
from pushfail.rollout import Evaluator, export_policy  # noqa: E402
from pushfail.vecenv import BatchedSubprocVecEnv  # noqa: E402

DATA = Path(os.environ.get("PUSHFAIL_DATA", ROOT / "data"))
SHAPES = str(DATA / "shapes.pkl")


def eval_sets(df, n_val=64, n_test=150, seed=12345):
    rng = np.random.default_rng(seed)
    pol = df[df.split == "policy"].sid.to_numpy()
    tst = df[df.split == "test"].sid.to_numpy()
    V = rng.choice(pol, size=min(n_val, len(pol)), replace=False)
    T = rng.choice(tst, size=min(n_test, len(tst)), replace=False)
    # зерно зависит от формы: у каждой формы свои цели, одинаковые для всех контрольных точек
    val_eps = [(int(s), 10_000_000 + 1_000 * int(s) + j) for s in V for j in range(2)]
    test_eps = [(int(s), 20_000_000 + 1_000 * int(s) + j) for s in T for j in range(2)]
    return val_eps, test_eps


class TrainCallback(BaseCallback):
    def __init__(self, args, sampler, evaluator, val_eps, test_eps, out: Path, cfg: EnvConfig):
        super().__init__()
        self.cfg = cfg
        self.args, self.sampler, self.ev = args, sampler, evaluator
        self.val_eps, self.test_eps, self.out = val_eps, test_eps, out
        self.level = 0.0
        self.next_eval = 0
        self.log = []
        self.train_eps = []
        self.t0 = time.time()
        self.session_start = time.time()
        self.stopped_by_time = False

    def _on_rollout_start(self):
        torch.set_num_threads(1)  # при сборе опыта батч маленький, лишние потоки только мешают
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.args.eval_every
            self.save_state()
        p = self.sampler.probs(self.level)
        self.training_env.env_method("set_probs", p)
        if isinstance(self.sampler, GoalSampler):
            first = not getattr(self, "_goal_sent", False)
            self.training_env.env_method("set_goal_curriculum", self.sampler.goal_model, self.level,
                                         shape_feats=self.sampler.shape_feats if first else None)
            self._goal_sent = True
        self._sids = []

    def _on_step(self):
        if self.args.max_hours and time.time() - self.session_start > self.args.max_hours * 3600:
            # лимит времени сессии (Kaggle: 12 ч): сохранить состояние и остановиться, следующий запуск продолжит
            self.stopped_by_time = True
            return False
        infos = self.locals["infos"]
        self._sids.append([i["shape_id"] for i in infos])
        for i in infos:
            if "episode_result" in i:
                self.train_eps.append((i["episode_result"]["success"], i["episode_result"]["return"]))
        return True

    def _on_rollout_end(self):
        torch.set_num_threads(self.args.threads)
        if isinstance(self.sampler, PLRSampler):
            adv = np.abs(self.model.rollout_buffer.advantages)          # (n_steps, n_envs)
            starts = self.model.rollout_buffer.episode_starts            # 1 на первом шаге эпизода
            sids = np.asarray(self._sids)
            updates = []
            for e in range(adv.shape[1]):
                seg_start = 0
                for t in range(1, adv.shape[0] + 1):
                    if t == adv.shape[0] or starts[t, e]:
                        updates.append((int(sids[seg_start, e]), float(adv[seg_start:t, e].mean())))
                        seg_start = t
            self.sampler.update(updates)

    def save_state(self):
        """Промежуточная точка для возобновления: модель PPO и состояние обучения (запись через временный файл)."""
        tmp = self.out / "latest_model.tmp.zip"
        self.model.save(tmp)
        os.replace(tmp, self.out / "latest_model.zip")
        state = {"log": self.log, "next_eval": self.next_eval, "level": self.level, "sampler": self.sampler,
                 "train_eps": self.train_eps[-2000:], "wall": time.time() - self.t0,
                 "num_timesteps": self.num_timesteps}
        with open(self.out / "state.tmp.pkl", "wb") as f:
            pickle.dump(state, f)
        os.replace(self.out / "state.tmp.pkl", self.out / "state.pkl")

    def load_state(self, state):
        self.log, self.next_eval, self.level = state["log"], state["next_eval"], state["level"]
        self.sampler, self.train_eps = state["sampler"], state["train_eps"]
        self.t0 = time.time() - state["wall"]

    def _evaluate(self):
        w = export_policy(self.model)
        res = self.ev.run(w, self.val_eps + self.test_eps, chunk=4)   # одним списком: процессы не простаивают
        val, tst = res[:len(self.val_eps)], res[len(self.val_eps):]
        self.level = float(np.mean([r["success"] for r in val]))
        row = {"timesteps": self.num_timesteps, "level": self.level,
               "test_success": float(np.mean([r["success"] for r in tst])),
               "test_pos_err": float(np.mean([r["pos_err"] for r in tst])),
               "test_rot_err": float(np.mean([r["rot_err"] for r in tst])),
               "test_pos_success": float(np.mean([r["pos_err"] <= self.cfg.eps_pos for r in tst])),
               "test_rot_success": float(np.mean([r["rot_err"] <= self.cfg.eps_rot for r in tst])),
               "train_success": float(np.mean([e[0] for e in self.train_eps[-1000:]])) if self.train_eps else np.nan,
               "train_return": float(np.mean([e[1] for e in self.train_eps[-1000:]])) if self.train_eps else np.nan,
               "wall_s": time.time() - self.t0}
        self.log.append(row)
        pd.DataFrame(self.log).to_csv(self.out / "log.csv", index=False)
        with open(self.out / "checkpoints" / f"step_{self.num_timesteps:09d}.pkl", "wb") as f:
            pickle.dump({"weights": w, "level": self.level, "timesteps": self.num_timesteps}, f)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampler", default="uniform", choices=["uniform", "plr", "predictor_static", "predictor_level", "goal"])
    ap.add_argument("--predictor", default=str(ROOT / "results" / "predictor" / "curriculum_predictors.pkl"))
    ap.add_argument("--goal-model", default=str(ROOT / "data" / "goal_model.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=48)
    ap.add_argument("--n-procs", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--n-steps", type=int, default=256, help="шагов сбора на среду")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-epochs", type=int, default=10)
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--env", default="{}", help='переопределение EnvConfig в JSON, например {"eps_pos": 0.03}')
    ap.add_argument("--max-hours", type=float, default=0.0, help="остановиться с сохранением через столько часов")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    df = pd.read_csv(DATA / "shapes.csv").set_index("sid", drop=False)
    pol_ids = df[df.split == "policy"].sid.to_numpy()
    out = Path(args.out or ROOT / "results" / "runs" / f"{args.sampler}_s{args.seed}")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)

    if args.sampler == "uniform":
        sampler = UniformSampler(pol_ids)
    elif args.sampler == "goal":
        sampler = GoalSampler(pol_ids, json.load(open(args.goal_model)), df)
    elif args.sampler == "plr":
        sampler = PLRSampler(pol_ids)
    else:
        with open(args.predictor, "rb") as f:
            preds = pickle.load(f)
        key = "level" if args.sampler == "predictor_level" else "static"
        sampler = PredictorSampler(pol_ids, preds[key], df, use_level=(key == "level"))
    # порядок форм в среде должен совпадать с порядком вероятностей сэмплера
    env_ids = sampler.ids

    over = json.loads(args.env)
    for k in ("goal_dist", "mass", "mu_floor", "mu_pusher", "start_gap"):
        if k in over:
            over[k] = tuple(over[k])
    cfg = EnvConfig(**over)

    def make(i):
        return lambda: PushEnv(SHAPES, shape_ids=env_ids, seed=args.seed * 1000 + i, cfg=cfg)

    venv = BatchedSubprocVecEnv([make(i) for i in range(args.n_envs)], args.n_procs)
    evaluator = Evaluator(SHAPES, cfg=cfg, workers=args.workers)
    val_eps, test_eps = eval_sets(df)
    cb = TrainCallback(args, sampler, evaluator, val_eps, test_eps, out, cfg)
    if (out / "latest_model.zip").exists() and (out / "state.pkl").exists():
        # возобновление с последней промежуточной точки
        model = PPO.load(out / "latest_model.zip", env=venv, device="cpu")
        with open(out / "state.pkl", "rb") as f:
            cb.load_state(pickle.load(f))
        print(f"возобновление с {model.num_timesteps} шагов", flush=True)
    else:
        model = PPO("MlpPolicy", venv, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
                    learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=args.seed, verbose=0,
                    device="cpu",
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-1.0))
    remaining = args.steps - model.num_timesteps
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=False)
        if cb.stopped_by_time:
            cb.save_state()
            print(f"остановка по времени на {model.num_timesteps} шагах, состояние сохранено", flush=True)
        else:
            cb._evaluate()
            cb.save_state()
            model.save(out / "final_model")
            (out / "DONE").write_text(str(model.num_timesteps))
    venv.close()
    evaluator.close()


if __name__ == "__main__":
    main()
