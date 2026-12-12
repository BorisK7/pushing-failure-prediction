"""Векторная среда SB3, в которой каждый процесс ведёт несколько сред.

В Windows обмен через каналы дорог, поэтому одно сообщение на процесс за шаг
вместо одного на среду заметно ускоряет сбор опыта.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv


def _worker(remote, parent, fns):
    parent.close()
    envs = [fn() for fn in fns.var]
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            out = []
            for env, a in zip(envs, data):
                obs, r, term, trunc, info = env.step(a)
                done = term or trunc
                if done:
                    info["terminal_observation"] = obs
                    info["TimeLimit.truncated"] = trunc and not term
                    obs, _ = env.reset()
                out.append((obs, r, done, info))
            remote.send(out)
        elif cmd == "reset":
            remote.send([env.reset()[0] for env in envs])
        elif cmd == "method":
            name, args, kwargs = data
            remote.send([getattr(env, name)(*args, **kwargs) for env in envs])
        elif cmd == "attr":
            remote.send([getattr(env, data) for env in envs])
        elif cmd == "close":
            remote.close()
            break
        elif cmd == "spaces":
            remote.send((envs[0].observation_space, envs[0].action_space))


class BatchedSubprocVecEnv(VecEnv):
    def __init__(self, env_fns, n_procs: int):
        self.n = len(env_fns)
        groups = np.array_split(np.arange(self.n), n_procs)
        self.groups = [g for g in groups if len(g)]
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for g in self.groups:
            r, w = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(w, r, CloudpickleWrapper([env_fns[i] for i in g])), daemon=True)
            p.start()
            w.close()
            self.remotes.append(r)
            self.procs.append(p)
        self.remotes[0].send(("spaces", None))
        obs_space, act_space = self.remotes[0].recv()
        super().__init__(self.n, obs_space, act_space)
        self._actions = None

    def step_async(self, actions):
        self._actions = actions
        for r, g in zip(self.remotes, self.groups):
            r.send(("step", actions[g]))

    def step_wait(self):
        obs, rews, dones, infos = [], [], [], []
        for r in self.remotes:
            for o, rew, d, info in r.recv():
                obs.append(o)
                rews.append(rew)
                dones.append(d)
                infos.append(info)
        return np.stack(obs), np.array(rews, dtype=np.float32), np.array(dones), infos

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.stack([o for r in self.remotes for o in r.recv()])

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)

    def _targets(self, indices):
        idx = range(self.n) if indices is None else ([indices] if isinstance(indices, int) else indices)
        idx = set(idx)
        return [(k, [j for j, i in enumerate(g) if i in idx]) for k, g in enumerate(self.groups)]

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        res = []
        for r in self.remotes:
            r.send(("method", (method_name, method_args, method_kwargs)))
        for r in self.remotes:
            res.extend(r.recv())
        return res if indices is None else [res[i] for i in ([indices] if isinstance(indices, int) else indices)]

    def get_attr(self, attr_name, indices=None):
        for r in self.remotes:
            r.send(("attr", attr_name))
        res = [x for r in self.remotes for x in r.recv()]
        return res if indices is None else [res[i] for i in ([indices] if isinstance(indices, int) else indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.n

    def seed(self, seed=None):
        return [None] * self.n
