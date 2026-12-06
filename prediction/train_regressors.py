"""
Train Linear Regression and Random Forest to predict the queue 30 s ahead.

    python -m prediction.train_regressors --scenario cologne1

Outputs models/regressors_<scenario>.joblib and results/regression_<scenario>.json
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C

TARGET = "queue_in_30s"
DROP = ["episode", "split", "seed", "demand", "controller", "t", "requested", "applied",
        "reason", "reward", TARGET, "avg_max_wait_in_30s"]


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def main(scenario):
    df = pd.read_csv(C.DATA_DIR / f"regression_{scenario}.csv")
    feats = [c for c in df.columns if c not in DROP]
    tr, te = df[df.split == "train"], df[df.split == "test"]
    Xtr, ytr, Xte, yte = tr[feats], tr[TARGET], te[feats], te[TARGET]

    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=0),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                                           l2_regularization=1.0, random_state=0),
    }
    out = {"features": feats, "n_train": len(tr), "n_test": len(te), "target": TARGET, "models": {}}
    # naive persistence baseline: queue in 30 s = queue now
    out["models"]["Persistence (no ML)"] = metrics(yte, te["total_halted"])
    for name, m in models.items():
        m.fit(Xtr, ytr)
        out["models"][name] = metrics(yte, m.predict(Xte))
    lr = models["Linear Regression"]
    out["lr_coefficients"] = dict(sorted(zip(feats, lr[-1].coef_.round(4).tolist()), key=lambda kv: -abs(kv[1]))[:15])
    out["best_model"] = max((k for k in models), key=lambda k: out["models"][k]["R2"])
    rf = models["Random Forest"]
    out["rf_importance"] = dict(sorted(zip(feats, rf.feature_importances_.round(4).tolist()), key=lambda kv: -kv[1])[:15])

    C.MODEL_DIR.mkdir(exist_ok=True); C.RESULTS_DIR.mkdir(exist_ok=True)
    joblib.dump({"models": models, "features": feats}, C.MODEL_DIR / f"regressors_{scenario}.joblib", compress=3)
    sample = te.sample(min(400, len(te)), random_state=0).sort_index()
    pd.DataFrame({"actual": sample[TARGET].values,
                  "linear": models["Linear Regression"].predict(sample[feats]),
                  "forest": models["Random Forest"].predict(sample[feats]),
                  "boost": models["Gradient Boosting"].predict(sample[feats])}).to_csv(
        C.RESULTS_DIR / f"regression_preds_{scenario}.csv", index=False)
    (C.RESULTS_DIR / f"regression_{scenario}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["models"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="cologne1", choices=list(C.SCENARIOS))
    main(ap.parse_args().scenario)
