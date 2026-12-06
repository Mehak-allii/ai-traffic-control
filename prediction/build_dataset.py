"""
Builds the step-log dataset and the queue-prediction (regression) dataset.

Step logs: one row every 5 s of simulated time, from Fixed-Time,
Max-Pressure and Random controllers, across every demand level and a set of
seeds. Saved to data/step_logs_<scenario>.csv.

Regression dataset: the same rows plus lag features and the TARGET
'queue_in_30s' = total halted vehicles on all approaches 30 s later.
Saved to data/regression_<scenario>.csv with a 'split' column decided by
seed (train / val / test), so no test day is ever used for training.

    python -m prediction.build_dataset --scenario cologne1
"""
import argparse
import random

import pandas as pd

import config as C
from controllers.baselines import Controller, FixedTime, MaxPressure
from env.traffic_env import TrafficEnv


class RandomController(Controller):
    """Random phase requests (guard still keeps it safe) – adds variety to the data."""
    name = "Random"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def act(self, env, obs):
        return self.rng.randrange(env.n_phases) if self.rng.random() < 0.3 else env.cur


SEEDS = {"train": [1, 2, 3, 4], "val": [11], "test": [16, 17]}


def build(scenario: str):
    C.DATA_DIR.mkdir(exist_ok=True)
    rows = []
    n = 0
    for split, seeds in SEEDS.items():
        for seed in seeds:
            for demand in C.DEMAND_LEVELS:
                for ctrl in (FixedTime(), MaxPressure(), RandomController(seed)):
                    env = TrafficEnv(scenario, demand, seed, log_steps=True)
                    env.run(ctrl)
                    df = pd.DataFrame(env.step_log)
                    # rename real edge ids to readable approach names A1..An
                    ren = {}
                    for i, ap in enumerate(env.approaches):
                        for k in ("count", "halted", "speed", "max_wait"):
                            ren[f"{ap}|{k}"] = f"A{i+1}_{k}"
                    df = df.rename(columns=ren)
                    df.insert(0, "episode", n)
                    df.insert(1, "split", split)
                    df.insert(2, "seed", seed)
                    df.insert(3, "demand", demand)
                    df.insert(4, "controller", ctrl.name)
                    rows.append(df)
                    n += 1
                    print(f"[{n}] {split} seed={seed} {demand:6s} {ctrl.name:12s} rows={len(df)}", flush=True)
    logs = pd.concat(rows, ignore_index=True)
    logs.to_csv(C.DATA_DIR / f"step_logs_{scenario}.csv", index=False)

    # ---- regression dataset -------------------------------------------
    h = C.PREDICT_HORIZON_S // C.DECISION_INTERVAL_S
    reg = []
    for _, g in logs.groupby("episode"):
        g = g.sort_values("t").copy()
        g["halted_lag1"] = g["total_halted"].shift(1)
        g["halted_lag2"] = g["total_halted"].shift(2)
        g["count_change_30s"] = g["total_count"] - g["total_count"].shift(h)
        g["queue_in_30s"] = g["total_halted"].shift(-h)                 # TARGET
        g["avg_max_wait_in_30s"] = g.filter(like="_max_wait").mean(axis=1).shift(-h)  # second target
        reg.append(g.dropna())
    reg = pd.concat(reg, ignore_index=True)
    reg = pd.get_dummies(reg, columns=["phase"], prefix="phase", dtype=int)
    reg.to_csv(C.DATA_DIR / f"regression_{scenario}.csv", index=False)
    print(f"step logs: {len(logs)} rows | regression: {len(reg)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="cologne1", choices=list(C.SCENARIOS))
    build(ap.parse_args().scenario)
