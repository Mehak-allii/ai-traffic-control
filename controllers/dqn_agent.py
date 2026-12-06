"""
Deep Q-Network agent (implemented from scratch with PyTorch).

Final version: Dueling Double DQN with n-step returns, learning from
demonstrations (DQfD-style).
  * Dueling network      Q(s,a) = V(s) + A(s,a) − mean_a A(s,a)
  * Double DQN target    next action chosen by the online net, valued by the target net
  * n-step returns       reward over the next N decisions, so the effect of a switch
                         (which only pays off 10–20 s later) is learned faster
  * Demonstrations       transitions from the Max-Pressure controller are stored in the
                         replay buffer and a large-margin loss teaches the agent to
                         rank the demonstrated action highest – then RL improves on it
  * Huber loss, gradient clipping, target network
"""
from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config as C
from controllers.baselines import Controller


class QNetwork(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden=(128, 128), dueling: bool = False):
        super().__init__()
        layers, last = [], n_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        self.body = nn.Sequential(*layers)
        self.dueling = dueling
        if dueling:
            self.value = nn.Sequential(nn.Linear(last, 64), nn.ReLU(), nn.Linear(64, 1))
            self.adv = nn.Sequential(nn.Linear(last, 64), nn.ReLU(), nn.Linear(64, n_out))
        else:
            self.head = nn.Linear(last, n_out)

    def forward(self, x):
        h = self.body(x)
        if self.dueling:
            a = self.adv(h)
            return self.value(h) + a - a.mean(dim=1, keepdim=True)
        return self.head(h)


class ReplayBuffer:
    """Stores (state, action, n-step return, state after n steps, done, gamma^n, is_demo)."""

    def __init__(self, size: int):
        self.buf = deque(maxlen=size)

    def add(self, s, a, r, s2, d, g=None, demo=False):
        self.buf.append((s, a, r, s2, d, C.DQN["gamma"] if g is None else g, float(demo)))

    def sample(self, n: int):
        batch = random.sample(self.buf, n)
        s, a, r, s2, d, g, demo = map(np.array, zip(*batch))
        f = lambda x, t=torch.float32: torch.as_tensor(x, dtype=t)
        return f(s), f(a, torch.int64), f(r), f(s2), f(d), f(g), f(demo)

    def __len__(self):
        return len(self.buf)


class DQNAgent(Controller):
    """mode = "phase":       the agent picks one of the green phases directly.
       mode = "keep_switch": the agent decides WHEN to change (0 = keep, 1 = switch);
                             on a switch the next phase is the one with the highest
                             pressure (oldest wait breaks ties)."""
    name = "DQN (AI)"

    def __init__(self, n_state: int, n_actions: int, cfg: dict | None = None, mode: str = "phase"):
        self.mode = mode
        self.cfg = dict(C.DQN, **(cfg or {}))
        self.n_state, self.n_actions = n_state, n_actions
        duel = self.cfg.get("dueling", False)
        self.q = QNetwork(n_state, n_actions, self.cfg["hidden"], duel)
        self.q_target = QNetwork(n_state, n_actions, self.cfg["hidden"], duel)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg["lr"])
        self.buffer = ReplayBuffer(self.cfg["buffer_size"])
        self.epsilon = 0.0          # greedy unless training sets it
        self.steps = 0

    # ----------------------------------------------------------- acting
    def q_values(self, obs) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()

    def choose(self, obs) -> int:
        """Index of the network's action (0..n_actions-1), epsilon-greedy."""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return int(np.argmax(self.q_values(obs)))

    @staticmethod
    def next_phase(env) -> int:
        pres = env.phase_pressure()
        waits = env.phase_wait()
        others = [p for p in range(env.n_phases) if p != env.cur]
        return max(others, key=lambda p: (pres[p], waits[p]))

    def to_phase(self, env, idx: int) -> int:
        if self.mode == "keep_switch":
            return env.cur if idx == 0 else self.next_phase(env)
        return idx

    def act(self, env, obs) -> int:
        return self.to_phase(env, self.choose(obs))

    # ----------------------------------------------------------- learning
    def learn(self, min_size: int | None = None) -> float | None:
        need = self.cfg["learning_starts"] if min_size is None else min_size
        if len(self.buffer) < max(self.cfg["batch_size"], need):
            return None
        s, a, r, s2, d, g, demo = self.buffer.sample(self.cfg["batch_size"])
        qs = self.q(s)
        q = qs.gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            a2 = self.q(s2).argmax(1, keepdim=True)                   # Double DQN
            q2 = self.q_target(s2).gather(1, a2).squeeze(1)
            target = r + g * (1 - d) * q2
        loss = nn.functional.smooth_l1_loss(q, target)
        lam = self.cfg.get("demo_margin_weight", 0.0)
        if lam > 0 and demo.sum() > 0:                                 # large-margin demonstration loss
            margin = torch.full_like(qs, self.cfg.get("demo_margin", 0.8))
            margin.scatter_(1, a.unsqueeze(1), 0.0)
            j = ((qs + margin).max(1).values - q) * demo
            loss = loss + lam * j.sum() / demo.sum()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.steps += 1
        if self.steps % self.cfg["target_update_steps"] == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    # ----------------------------------------------------------- io
    def save(self, path: Path, meta: dict | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.q.state_dict(), "n_state": self.n_state, "mode": self.mode,
                    "n_actions": self.n_actions, "cfg": self.cfg, "meta": meta or {}}, path)

    @classmethod
    def load(cls, path: Path) -> "DQNAgent":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(ck["n_state"], ck["n_actions"], ck["cfg"], ck.get("mode", "phase"))
        agent.q.load_state_dict(ck["state_dict"])
        agent.q.eval()
        agent.meta = ck.get("meta", {})
        return agent
