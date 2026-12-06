"""
Central configuration for the AI Traffic Signal Control project.

Every tunable number used by the simulator, the controllers, the DQN and the
datasets lives here so the report can point to one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENARIO_DIR = ROOT / "scenarios"
BASE_DIR = SCENARIO_DIR / "base"          # untouched RESCO files
GEN_DIR = SCENARIO_DIR / "generated"      # our mixed-traffic route files
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

# --------------------------------------------------------------------------
# Scenarios (RESCO benchmark, single intersections)
# --------------------------------------------------------------------------
SCENARIOS = {
    "city4way": {"label": "4-way crossroads (city)", "begin": 0, "end": 3600, "peds_per_hour": 420, "kind": "4-way"},
    "tjunction": {"label": "3-way T-junction", "begin": 0, "end": 3600, "peds_per_hour": 240, "kind": "3-way"},
    "oneway": {"label": "One-way street × two-way road", "begin": 0, "end": 3600, "peds_per_hour": 300, "kind": "1-way"},
    "midblock": {"label": "Two-way road · pedestrian crossing", "begin": 0, "end": 3600, "peds_per_hour": 360,
                 "kind": "2-way"},
    "cologne1": {"label": "Cologne – real junction (RESCO)", "begin": 25200, "end": 28800, "peds_per_hour": 150,
                 "kind": "real"},
    "ingolstadt1": {"label": "Ingolstadt – real junction (RESCO)", "begin": 57600, "end": 61200, "peds_per_hour": 120,
                    "kind": "real"},
}

# Demand levels: multiplier applied to the RESCO vehicle counts
DEMAND_LEVELS = {
    "low": 0.6,
    "normal": 1.0,
    "high": 1.4,
    "surge": 1.0,  # normal demand + one approach doubled for 15 minutes
}
SURGE_DURATION_S = 15 * 60
SURGE_FACTOR = 2.0

SEEDS = {
    "train": list(range(1, 11)),
    "val": list(range(11, 16)),
    "test": list(range(16, 26)),
}

# Vehicle mix (share of all vehicles). Ambulances are added on top.
VEHICLE_MIX = {
    "car": 0.72,
    "motorbike": 0.14,
    "truck": 0.06,
    "bus": 0.04,
    "van": 0.04,
}
AMBULANCES_PER_HOUR = 4

# --------------------------------------------------------------------------
# Signal timing and safety rules (applied to EVERY controller)
# --------------------------------------------------------------------------
DECISION_INTERVAL_S = 5      # controller is asked for an action every 5 s
MIN_GREEN_S = 10             # a green phase is held at least this long
MAX_GREEN_S = 60             # ... and at most this long
YELLOW_S = 3                 # yellow between greens
ALL_RED_S = 2                # minimum all-red after yellow ...
ALL_RED_MAX_S = 8            # ... extended until the junction box is empty (max 8 s)
PROTECTED_TURNS_ONLY = False # True: turns only move on a protected green arrow; permitted left
                             # turns (giving way inside the junction) are disabled. Safer, slower.

# Fairness / anti-starvation: no approach may wait longer than this.
# If the oldest waiting vehicle on a red approach exceeds MAX_WAIT_S, that
# approach is served next no matter what the controller wants.
MAX_WAIT_S = 90

# Detection zone: each approach is watched from the stop line back this far,
# across road-segment joins (like a real 150 m radar / loop-detector zone)
DETECTION_M = 250

# Queue-clearing green: a new green is held long enough to drain the queue that
# was waiting for it (start-up + HEADWAY_S per car on the busiest lane, max 45 s),
# released early if the road is empty or traffic is not moving.
QUEUE_CLEARING = True
STARTUP_S = 4
HEADWAY_S = 2.0
QUEUE_GREEN_MAX_S = 45

# Blocked lane: if the front car of a GREEN lane has not moved for this long
# (e.g. a left-turner waiting for a gap), that movement gets a protected arrow
BLOCKED_S = 12

# Pedestrians
MAX_PED_WAIT_S = 60          # nobody waits at the kerb longer than this (pedestrian fairness rule)
PED_WEIGHT = 1.0             # a waiting person counts like a waiting vehicle in pressure and reward
PED_CLEAR_MAX_S = 12         # all-red may be held up to this long while people finish crossing

# Emergency priority
EMERGENCY_DETECT_M = 200     # look-ahead distance on incoming lanes
EMERGENCY_MIN_GREEN_S = 5    # may cut a green short to this when an ambulance comes
EMERGENCY_MAX_PRIORITY_S = 60  # stop prioritising an ambulance that is stuck for longer than this

# --------------------------------------------------------------------------
# Fixed-time baseline
# --------------------------------------------------------------------------
FIXED_GREEN_S = 30

# --------------------------------------------------------------------------
# Reward  R = -(ALPHA*halted + BETA*wait_pressure + GAMMA*switched)
# --------------------------------------------------------------------------
REWARD_ALPHA = 1.0      # total halted vehicles in the detection zones
REWARD_BETA = 1.0       # per road: (oldest wait - 45 s) / 10 s, only when above 45 s -> fairness
REWARD_WAIT_FREE_S = 45
REWARD_GAMMA = 5.0      # a switch wastes ~5 s of yellow + all-red, so it must be worth it
REWARD_EMERGENCY = 2.0  # per second an ambulance is halted at the junction

# --------------------------------------------------------------------------
# DQN hyper-parameters
# --------------------------------------------------------------------------
DQN = {
    "algorithm": "Dueling Double DQN + 3-step returns + learning from demonstrations",
    "hidden": [256, 256],
    "dueling": True,
    "n_step": 3,
    "lr": 5e-4,
    "gamma": 0.98,
    "buffer_size": 100_000,
    "batch_size": 64,
    "target_update_steps": 1000,
    "demo_episodes": 8,          # days of Max-Pressure demonstrations
    "pretrain_steps": 6000,      # gradient steps on demonstrations before RL
    "demo_margin": 0.8,          # large-margin loss: demonstrated action must win by this much
    "demo_margin_weight": 0.5,
    "eps_start": 0.25,           # starts from a good (imitated) policy, so little random exploration
    "eps_end": 0.02,
    "eps_decay_fraction": 0.6,
    "episodes": 70,
    "val_every": 10,
    "learning_starts": 1_000,
    "label_requested": 0,        # 1: learn from the action requested (used for Cologne's 8-phase signal)
}

# --------------------------------------------------------------------------
# Regression dataset
# --------------------------------------------------------------------------
PREDICT_HORIZON_S = 30   # predict total queue 30 s ahead
