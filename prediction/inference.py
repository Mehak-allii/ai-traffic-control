"""
Inference helpers for the queue-prediction models.

The same preparation is used everywhere a prediction is made (the Streamlit
what-if predictor and the tests), so training and inference see the features
in the same order, with the same derived totals, and bad input is rejected
with a clear message instead of a crash or a silent wrong number.
"""
from __future__ import annotations

import math
from functools import lru_cache

import pandas as pd

import config as C

MAX_PER_APPROACH = 200          # more vehicles than this on one approach is not physical
DERIVED = ("total_halted", "total_count", "halted_lag1", "halted_lag2")


class InputError(ValueError):
    """Raised when an input to the predictor is missing, non-numeric or out of range."""


@lru_cache(maxsize=None)
def load_bundle(scenario: str) -> dict:
    if scenario not in C.SCENARIOS:
        raise InputError(f"Unknown junction layout '{scenario}'. Choose one of: {', '.join(C.SCENARIOS)}")
    path = C.MODEL_DIR / f"regressors_{scenario}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No trained regressors for '{scenario}' ({path.name}). "
                                f"Run: python -m prediction.train_regressors --scenario {scenario}")
    import joblib
    return joblib.load(path)


def n_approaches(features) -> int:
    return sum(1 for f in features if f.endswith("_count") and f.startswith("A"))


def prepare(raw: dict, features: list) -> pd.DataFrame:
    """Validate a raw input dict and return a one-row frame in training order.

    Totals and lag features are recomputed from the per-approach values so they
    are always consistent with what the model saw during training.
    """
    if not isinstance(raw, dict):
        raise InputError("Input must be a dict of feature -> number")
    row = {}
    for f in features:
        if f in DERIVED:
            continue
        if f not in raw:
            raise InputError(f"Missing input: '{f}'")
        v = raw[f]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise InputError(f"'{f}' must be a number, got {raw[f]!r}") from None
        v = float(v)
        if math.isnan(v) or math.isinf(v):
            raise InputError(f"'{f}' must be a finite number")
        if v < 0 and f != "count_change_30s":
            raise InputError(f"'{f}' cannot be negative (got {v:g})")
        row[f] = v
    n = n_approaches(features)
    for i in range(1, n + 1):
        c, h = row[f"A{i}_count"], row[f"A{i}_halted"]
        if c > MAX_PER_APPROACH:
            raise InputError(f"A{i}_count = {c:g} is above the physical limit of {MAX_PER_APPROACH}")
        if h > c:
            raise InputError(f"A{i}: stopped vehicles ({h:g}) cannot exceed vehicles on the approach ({c:g})")
    row["total_halted"] = sum(row[f"A{i}_halted"] for i in range(1, n + 1))
    row["total_count"] = sum(row[f"A{i}_count"] for i in range(1, n + 1))
    row["halted_lag1"] = raw.get("halted_lag1", row["total_halted"])
    row["halted_lag2"] = raw.get("halted_lag2", row["total_halted"])
    for lag in ("halted_lag1", "halted_lag2"):
        if not isinstance(row[lag], (int, float)) or row[lag] < 0:
            raise InputError(f"'{lag}' must be a non-negative number")
    return pd.DataFrame([row])[features]


def predict(scenario: str, raw: dict) -> dict:
    """Queue (stopped vehicles) 30 s ahead from every trained model, clipped at 0."""
    b = load_bundle(scenario)
    X = prepare(raw, b["features"])
    return {name: max(0.0, float(m.predict(X)[0])) for name, m in b["models"].items()}
