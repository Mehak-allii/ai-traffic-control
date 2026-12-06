"""
Train the DQN signal controller (Dueling Double DQN, n-step, learning from demonstrations).

    python -m training.train_dqn --scenario city4way --episodes 70

Stages
  1. Demonstrations – DEMO_EPISODES days controlled by Max-Pressure; every decision
     is stored in the replay buffer marked as a demonstration.
  2. Pre-training   – PRETRAIN_STEPS gradient steps on demonstrations only (TD loss +
     large-margin loss). Result ≈ Max-Pressure; it is validated and kept as a candidate.
  3. Reinforcement learning – the agent now controls the signal itself (epsilon-greedy,
     half of the exploratory moves still copy Max-Pressure) and improves on the teacher.
     Training days: seeds 1-10, all four demand levels, 35% of days with extra ambulances.
Every VAL_EVERY episodes the greedy policy is scored on validation days 11-13
(avg wait + 0.3 × 95th-percentile wait, vehicles and pedestrians); the best
checkpoint is saved. Test days 16-25 are never used here.
"""
import argparse
import json
import random
import time
from collections import deque

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)

import config as C
from controllers.baselines import MaxPressure
from controllers.dqn_agent import DQNAgent
from env.traffic_env import TrafficEnv


def score(m):
    s = m["avg_wait_s"] + 0.3 * m["p95_wait_s"]
    if m.get("peds_served"):
        s += 0.5 * m["ped_avg_wait_s"]
    return s


def validate(agent, scenario, seeds, demands=("normal", "high", "surge"), protected_seeds=()):
    """Greedy policy, full hour, normal + rush-hour traffic on validation days."""
    eps, agent.epsilon = agent.epsilon, 0.0
    vals = [score(TrafficEnv(scenario, d, s).run(agent)) for d in demands for s in seeds]
    vals += [score(TrafficEnv(scenario, "normal", s, protected_turns=True).run(agent)) for s in protected_seeds]
    agent.epsilon = eps
    return float(np.mean(vals))


def run_episode(agent, env, mode, n_step, demo=False, learn=True, guide=None):
    """One simulated hour. demo=True: Max-Pressure drives and transitions are demonstrations."""
    guide = guide or MaxPressure()
    obs = env.reset()
    guide.reset(env)
    window = deque()
    gamma = agent.cfg["gamma"]
    total, losses = 0.0, []

    def flush(final):
        while window and (len(window) >= n_step or final):
            R, g = 0.0, 1.0
            for (_, _, r_k, _, _) in window:
                R += g * r_k
                g *= gamma
            s0, a0 = window[0][0], window[0][1]
            s_n, d_n = window[-1][3], window[-1][4]
            agent.buffer.add(s0, a0, R, s_n, d_n, g, demo)
            window.popleft()
            if not final:
                break

    while not env.done():
        prev = env.cur
        if demo:
            ph = guide.act(env, obs)
            idx = (0 if ph == prev else 1) if mode == "keep_switch" else ph
        elif random.random() < agent.epsilon:
            if random.random() < 0.5:
                ph = guide.act(env, obs)
                idx = (0 if ph == prev else 1) if mode == "keep_switch" else ph
            else:
                idx = random.randrange(agent.n_actions)
        else:
            idx = int(np.argmax(agent.q_values(obs)))
        obs2, r, done, dec = env.step(agent.to_phase(env, idx))
        # learn from what was actually applied (the Signal Guard may have overridden it)
        if agent.cfg.get("label_requested", 0):
            a_done = idx                      # the action asked for (the guard is part of the environment)
        else:
            a_done = (0 if dec.applied == prev else 1) if mode == "keep_switch" else dec.applied
        window.append((obs, a_done, r, obs2, float(done)))
        flush(final=False)
        if learn:
            l = agent.learn()
            if l is not None:
                losses.append(l)
        obs, total = obs2, total + r
    flush(final=True)
    m = env.metrics.summary()
    env.close()
    return total, losses, m


def train(scenario: str, episodes: int, out_name: str | None = None, mode: str = "keep_switch"):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    cfg = C.DQN
    probe = TrafficEnv(scenario)
    agent = DQNAgent(probe.n_state, 2 if mode == "keep_switch" else probe.n_phases, mode=mode)
    model_path = C.MODEL_DIR / f"{out_name or ('dqn_' + scenario)}.pt"
    C.RESULTS_DIR.mkdir(exist_ok=True)
    demands = list(C.DEMAND_LEVELS)
    history, best = [], float("inf")
    meta = {"scenario": scenario, "in_lanes": probe.in_lanes, "n_phases": probe.n_phases,
            "algorithm": "Dueling Double DQN, 3-step, learning from demonstrations"}

    def checkpoint(ep, row):
        nonlocal best
        row["val_score"] = validate(agent, scenario, C.SEEDS["val"][:3])
        if row["val_score"] < best:
            best = row["val_score"]
            agent.save(model_path, dict(meta, episode=ep, val_score=best))
            row["saved"] = True

    # 1) demonstrations
    t0 = time.time()
    for k in range(cfg["demo_episodes"]):
        env = TrafficEnv(scenario, demands[k % 4], C.SEEDS["train"][k % 10])
        run_episode(agent, env, mode, cfg["n_step"], demo=True, learn=False)
    # 2) pre-training on demonstrations
    losses = [agent.learn(min_size=cfg["batch_size"]) for _ in range(cfg["pretrain_steps"])]
    row = {"episode": 0, "stage": "imitation", "loss": float(np.mean(losses[-500:])), "secs": round(time.time() - t0, 1)}
    checkpoint(0, row)
    history.append(row)
    print(json.dumps(row), flush=True)

    # 3) reinforcement learning
    for ep in range(1, episodes + 1):
        frac = min(1.0, ep / max(1, episodes * cfg["eps_decay_fraction"]))
        agent.epsilon = cfg["eps_start"] + (cfg["eps_end"] - cfg["eps_start"]) * frac
        seed = C.SEEDS["train"][ep % len(C.SEEDS["train"])]
        demand = demands[ep % len(demands)]
        rng = random.Random(ep)
        env = TrafficEnv(scenario, demand, seed, demo_ambulance_every_s=180 if rng.random() < 0.35 else None)
        t0 = time.time()
        total, losses, m = run_episode(agent, env, mode, cfg["n_step"])
        row = {"episode": ep, "stage": "rl", "seed": seed, "demand": demand, "epsilon": round(agent.epsilon, 3),
               "reward": total, "loss": float(np.mean(losses)) if losses else None,
               "avg_wait_s": m["avg_wait_s"], "max_wait_s": m["max_wait_s"],
               "ped_avg_wait_s": m.get("ped_avg_wait_s", 0.0), "secs": round(time.time() - t0, 1)}
        if ep % cfg["val_every"] == 0 or ep == episodes:
            checkpoint(ep, row)
        history.append(row)
        print(json.dumps(row), flush=True)
        pd.DataFrame(history).to_csv(C.RESULTS_DIR / f"training_{out_name or scenario}.csv", index=False)
    print(f"best validation score {best:.2f} -> {model_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="city4way", choices=list(C.SCENARIOS))
    ap.add_argument("--episodes", type=int, default=C.DQN["episodes"])
    ap.add_argument("--out", default=None, help="model file name (default dqn_<scenario>)")
    ap.add_argument("--mode", default="keep_switch", choices=["phase", "keep_switch"])
    ap.add_argument("--set", nargs="*", default=[], help="override DQN settings, e.g. --set lr=2e-4 demo_episodes=16")
    args = ap.parse_args()
    for kv in args.set:
        k, v = kv.split("=")
        C.DQN[k] = type(C.DQN[k])(float(v)) if not isinstance(C.DQN[k], list) else C.DQN[k]
    train(args.scenario, args.episodes, args.out, args.mode)
