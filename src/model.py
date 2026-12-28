"""Scoring, uncertainty, explanations and applicability checks for a saved model bundle."""
import numpy as np
import pandas as pd
import xgboost as xgb

from .features import FEATURES, USAGE_FEATURES, COMP_FEATS

LABELS = {
    "volt_mean_24h": "Voltage, 24h mean", "volt_std_24h": "Voltage, 24h variability", "volt_mean_7d": "Voltage, 7d mean",
    "rotate_mean_24h": "Rotation (load), 24h mean", "rotate_std_24h": "Rotation (load), 24h variability",
    "rotate_mean_7d": "Rotation (load), 7d mean",
    "pressure_mean_24h": "Pressure, 24h mean", "pressure_std_24h": "Pressure, 24h variability",
    "pressure_mean_7d": "Pressure, 7d mean",
    "vibration_mean_24h": "Vibration, 24h mean", "vibration_std_24h": "Vibration, 24h variability",
    "vibration_mean_7d": "Vibration, 7d mean",
    "vib_since_reset_mean": "Vibration since last maintenance", "vib_reset_shift": "Vibration drift since maintenance",
    "hours_since_any_maint": "Hours since any maintenance",
    **{f"error{i}_24h": f"Error {i} count, 24h" for i in range(1, 6)},
    **{f"comp{i}_hours_since_replace": f"Component {i} hours since replacement" for i in range(1, 5)},
    "age": "Machine age (years)", **{f"is_model{i}": f"Machine model {i}" for i in range(1, 5)},
}


def _members(bundle, X):
    return np.array([m.predict_proba(X[FEATURES])[:, 1] for m in bundle["models"]["xgboost"]])


def raw_score(bundle, X, name):
    if name == "xgboost":
        return _members(bundle, X).mean(axis=0)
    feats = USAGE_FEATURES if name == "baseline" else FEATURES
    return bundle["models"][name].predict_proba(X[feats])[:, 1]


def predict(bundle, X, name="xgboost"):
    """Calibrated probability of a fault within the horizon."""
    return bundle["calibrators"][name].predict(raw_score(bundle, X, name))


def predict_with_uncertainty(bundle, X):
    """Calibrated ensemble mean plus the range spanned by the bootstrap members."""
    iso = bundle["calibrators"]["xgboost"]
    members = _members(bundle, X)
    cal_members = np.array([iso.predict(m) for m in members])
    return pd.DataFrame({
        "prob": iso.predict(members.mean(axis=0)),
        "prob_low": cal_members.min(axis=0),
        "prob_high": cal_members.max(axis=0),
    }, index=X.index)


def explain(bundle, X):
    """Per-feature contributions (log-odds, averaged over ensemble members)."""
    d = xgb.DMatrix(X[FEATURES].astype(float), feature_names=FEATURES)
    c = np.mean([m.get_booster().predict(d, pred_contribs=True) for m in bundle["models"]["xgboost"]], axis=0)
    return pd.DataFrame(c[:, :-1], columns=FEATURES, index=X.index)


def top_factors(contrib_row, x_row, k=3):
    top = contrib_row.reindex(contrib_row.abs().sort_values(ascending=False).index)[:k]
    out = []
    for f, v in top.items():
        val = x_row[f]
        val = "n/a" if pd.isna(val) else f"{val:,.1f}"
        out.append(f"{LABELS.get(f, f)} = {val} ({'raises' if v > 0 else 'lowers'} risk)")
    return out


def applicability(bundle, row):
    """Reasons the score should be read as indicative only (AT-02). Empty list = within validated range."""
    notes = []
    mid = row.get("machineID")
    if row.get("operating_hours", 1e9) < 168:
        notes.append(f"Only {int(row['operating_hours'])} h of sensor history (< 7 days); 7-day features are incomplete.")
    missing_comp = [c.split("_")[0] for c in COMP_FEATS if pd.isna(row.get(c))]
    if missing_comp:
        notes.append(f"No maintenance record for {', '.join(missing_comp)}: component age unknown.")
    if mid not in bundle["train_machines"]:
        notes.append("Machine was not in the training population: score is a fleet-level estimate.")
    if mid not in bundle["machines_with_failures"]:
        notes.append("No recorded failure history for this machine: the model cannot be validated on it, "
                     "so treat the score as indicative, not certain.")
    if not any(row.get(f"is_model{i}", 0) == 1 for i in range(1, 5)):
        notes.append("Unknown machine model: model-type features fall back to none.")
    lo, hi = bundle["feature_ranges"]["low"], bundle["feature_ranges"]["high"]
    ood = [LABELS.get(f, f) for f in FEATURES if pd.notna(row.get(f)) and not (lo[f] <= row[f] <= hi[f])]
    if ood:
        notes.append("Outside the training range: " + ", ".join(ood[:4]) + (" ..." if len(ood) > 4 else ""))
    return notes
