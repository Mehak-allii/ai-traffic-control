"""
Benchmark every controller on unseen test days.

    python -m training.evaluate --scenario cologne1 --seeds 5

Writes results/eval_<scenario>.csv (one row per controller x demand x seed).
Adaptive controllers run with the Signal Guard (fairness + ambulance priority);
Fixed-Time and Longest-Queue are also run without it as conventional references.
"""
import argparse

import pandas as pd

import config as C
from controllers.baselines import FixedTime, LongestQueue, MaxPressure
from env.traffic_env import TrafficEnv


def main(scenario, n_seeds):
    from controllers.dqn_agent import DQNAgent
    mp = C.MODEL_DIR / f"dqn_{scenario}.pt"
    configs = [("Fixed-Time (no guard)", FixedTime(), False), ("Longest-Queue (no guard)", LongestQueue(), False),
               ("Fixed-Time", FixedTime(), True), ("Max-Pressure", MaxPressure(), True)]
    if mp.exists():
        configs.append(("DQN (AI)", DQNAgent.load(mp), True))
    rows = []
    for name, ctrl, guard in configs:
        for demand in C.DEMAND_LEVELS:
            for seed in C.SEEDS["test"][:n_seeds]:
                env = TrafficEnv(scenario, demand, seed, fairness=guard, ambulance_priority=guard)
                s = env.run(ctrl)
                rows.append({"controller": name, "turns": "normal", "demand": demand, "seed": seed, **s})
                print(name, demand, seed, round(s["avg_wait_s"], 1), flush=True)
    df = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(C.RESULTS_DIR / f"eval_{scenario}.csv", index=False)
    print(df.groupby(["turns", "controller"])[["avg_wait_s", "p95_wait_s", "max_wait_s", "amb_avg_stopped_s"]].mean().round(1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="cologne1", choices=list(C.SCENARIOS))
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    main(a.scenario, a.seeds)
