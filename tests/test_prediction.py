"""Queue-prediction models: representative inputs, invalid/boundary inputs, consistency."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

import config as C
from prediction.inference import InputError, load_bundle, predict, prepare

LAYOUTS = list(C.SCENARIOS)


def sample_test_rows(scenario, n=300):
    b = load_bundle(scenario)
    d = pd.read_csv(C.DATA_DIR / f"regression_{scenario}.csv")
    return b, d[d.split == "test"].sample(n, random_state=0)


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_split_has_no_leakage(scenario):
    d = pd.read_csv(C.DATA_DIR / f"regression_{scenario}.csv", usecols=["split", "seed"])
    seeds = {s: set(d[d.split == s].seed) for s in ("train", "val", "test")}
    assert seeds["train"] and seeds["test"]
    assert not seeds["train"] & seeds["test"], "a test day was used for training"
    assert not seeds["train"] & seeds["val"] and not seeds["val"] & seeds["test"]


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_models_reproduce_reported_test_score(scenario):
    """Real model predictions on unseen test rows match the R² reported in the app/report."""
    b, rows = sample_test_rows(scenario, 2000)
    rep = json.loads((C.RESULTS_DIR / f"regression_{scenario}.json").read_text())
    for name, m in b["models"].items():
        pred = m.predict(rows[b["features"]])
        r2 = r2_score(rows["queue_in_30s"], pred)
        assert abs(r2 - rep["models"][name]["R2"]) < 0.08, f"{name}: {r2:.3f} vs reported {rep['models'][name]['R2']:.3f}"


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_representative_inputs_beat_mean_guess(scenario):
    b, rows = sample_test_rows(scenario)
    best = load_json_best(scenario)
    pred = b["models"][best].predict(rows[b["features"]])
    err_model = np.abs(pred - rows["queue_in_30s"]).mean()
    err_mean = np.abs(rows["queue_in_30s"].mean() - rows["queue_in_30s"]).mean()
    assert err_model < err_mean


def load_json_best(scenario):
    rep = json.loads((C.RESULTS_DIR / f"regression_{scenario}.json").read_text())
    return rep.get("best_model") or "Random Forest"


def base_input(scenario):
    b = load_bundle(scenario)
    d = pd.read_csv(C.DATA_DIR / f"regression_{scenario}.csv", usecols=b["features"])
    return d.median().to_dict(), b


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_more_stopped_cars_predicts_longer_queue(scenario):
    """Not hard-coded: outputs respond to the input in the expected direction."""
    raw, b = base_input(scenario)
    n = sum(1 for f in b["features"] if f.endswith("_halted") and f.startswith("A"))
    low = dict(raw, **{f"A{i}_count": 3 for i in range(1, n + 1)}, **{f"A{i}_halted": 0 for i in range(1, n + 1)})
    high = dict(raw, **{f"A{i}_count": 30 for i in range(1, n + 1)}, **{f"A{i}_halted": 25 for i in range(1, n + 1)})
    pl, ph = predict(scenario, low), predict(scenario, high)
    for name in pl:
        assert ph[name] > pl[name], name


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_same_input_same_output(scenario):
    raw, _ = base_input(scenario)
    a, b = predict(scenario, raw), predict(scenario, dict(raw))
    # Random Forest sums trees in parallel, so the last digit (1e-15) can differ
    assert a == pytest.approx(b, rel=1e-9)


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_boundary_empty_and_full_junction(scenario):
    raw, b = base_input(scenario)
    empty = {k: 0 for k in raw}
    full = dict(raw, **{k: 40 for k in raw if k.endswith(("_count", "_halted"))})
    for r in (empty, full):
        out = predict(scenario, r)
        assert all(np.isfinite(v) and v >= 0 for v in out.values())


@pytest.mark.parametrize("bad, msg", [
    ({"drop": "A1_count"}, "Missing input"),
    ({"A1_count": "lots"}, "must be a number"),
    ({"A1_count": float("nan")}, "finite"),
    ({"A1_halted": -3}, "cannot be negative"),
    ({"A1_count": 5, "A1_halted": 9}, "cannot exceed"),
    ({"A1_count": 1000, "A1_halted": 0}, "physical limit"),
])
def test_invalid_inputs_are_rejected(bad, msg):
    raw, b = base_input("city4way")
    raw = dict(raw)
    if "drop" in bad:
        raw.pop(bad.pop("drop"))
    raw.update(bad)
    with pytest.raises(InputError, match=msg):
        predict("city4way", raw)


def test_unknown_layout_rejected():
    with pytest.raises(InputError, match="Unknown junction layout"):
        load_bundle("roundabout")


def test_preprocessing_matches_training_order():
    raw, b = base_input("cologne1")
    X = prepare(raw, b["features"])
    assert list(X.columns) == b["features"]
    assert X.total_halted[0] == sum(X[f"A{i}_halted"][0] for i in range(1, 5))
