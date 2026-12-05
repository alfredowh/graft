"""Small TD3 for the residual: MLP actor on the deployable observation, twin critics that also
see the privileged extras. Standard library + numpy + torch only."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i: int, o: int, h: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Buffer:
    def __init__(self, obs: int, extra: int, act: int, size: int = 300_000):
        self.o = np.zeros((size, obs), np.float32)
        self.e = np.zeros((size, extra), np.float32)
        self.a = np.zeros((size, act), np.float32)
        self.r = np.zeros((size, 1), np.float32)
        self.o2 = np.zeros((size, obs), np.float32)
        self.e2 = np.zeros((size, extra), np.float32)
        self.d = np.zeros((size, 1), np.float32)
        self.n, self.i, self.size = 0, 0, size

    def add(self, o, e, a, r, o2, e2, d) -> None:
        i = self.i
        self.o[i], self.e[i], self.a[i], self.r[i] = o, e, a, r
        self.o2[i], self.e2[i], self.d[i] = o2, e2, d
        self.i, self.n = (i + 1) % self.size, min(self.n + 1, self.size)

    def sample(self, b: int, dev: str):
        j = np.random.randint(0, self.n, b)
        return [
            torch.from_numpy(x[j]).to(dev)
            for x in (self.o, self.e, self.a, self.r, self.o2, self.e2, self.d)
        ]


class TD3:
    def __init__(
        self,
        obs: int,
        extra: int,
        act: int,
        dev: str = "cuda",
        gamma: float = 0.99,
        lr: float = 3e-4,
        tau: float = 0.005,
    ):
        self.dev, self.gamma, self.tau, self.act = dev, gamma, tau, act
        self.actor = mlp(obs, act).to(dev)
        nn.init.uniform_(self.actor[-1].weight, -1e-3, 1e-3)  # start as the base policy
        nn.init.zeros_(self.actor[-1].bias)
        self.q1, self.q2 = mlp(obs + extra + act, 1).to(dev), mlp(obs + extra + act, 1).to(dev)
        self.actor_t, self.q1_t, self.q2_t = (
            copy.deepcopy(m) for m in (self.actor, self.q1, self.q2)
        )
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=lr)
        self.updates = 0

    @torch.no_grad()
    def act_np(self, obs: np.ndarray, noise: float = 0.0) -> np.ndarray:
        a = torch.tanh(self.actor(torch.from_numpy(obs).to(self.dev).unsqueeze(0)))[0].cpu().numpy()
        if noise:
            a = a + noise * np.random.randn(self.act)
        return np.clip(a, -1.0, 1.0)

    def update(self, buf: Buffer, batch: int = 256) -> dict:
        o, e, a, r, o2, e2, d = buf.sample(batch, self.dev)
        with torch.no_grad():
            a2 = torch.tanh(self.actor_t(o2))
            a2 = (a2 + (0.2 * torch.randn_like(a2)).clamp(-0.5, 0.5)).clamp(-1, 1)
            x2 = torch.cat([o2, e2, a2], 1)
            y = r + self.gamma * (1 - d) * torch.min(self.q1_t(x2), self.q2_t(x2))
        x = torch.cat([o, e, a], 1)
        lq = F.mse_loss(self.q1(x), y) + F.mse_loss(self.q2(x), y)
        self.opt_q.zero_grad(set_to_none=True)
        lq.backward()
        self.opt_q.step()
        self.updates += 1
        out = {"q_loss": float(lq)}
        if self.updates % 2 == 0:
            la = -self.q1(torch.cat([o, e, torch.tanh(self.actor(o))], 1)).mean()
            self.opt_a.zero_grad(set_to_none=True)
            la.backward()
            self.opt_a.step()
            for m, t in ((self.actor, self.actor_t), (self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, pt in zip(m.parameters(), t.parameters(), strict=True):
                    pt.data.mul_(1 - self.tau).add_(self.tau * p.data)
            out["actor_loss"] = float(la)
        return out
