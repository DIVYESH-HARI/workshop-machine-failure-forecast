"""Build features, train baseline + 2 models, evaluate, and save the versioned bundle.

Run:  python -m src.train
"""
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data import MODELS, PROCESSED, REPORTS, ROOT, load_config, load_raw
from .evaluate import capacity, capacity_tradeoff, event_metrics, ranking_metrics, schedule
from .features import FEATURE_LEDGER, FEATURES, USAGE_FEATURES, build_snapshots, hourly_features
from .model import explain, predict, predict_with_uncertainty, raw_score, top_factors

MODEL_NAMES = {"baseline": "Usage-age baseline (LogReg)", "logreg": "Logistic regression (all features)",
               "xgboost": "XGBoost bootstrap ensemble"}


def split(snaps, cfg):
    hz = pd.Timedelta(hours=cfg["horizon_hours"])
    tr_end, va_end = pd.Timestamp(cfg["train_end"]), pd.Timestamp(cfg["val_end"])
    u = snaps[snaps["usable"] == 1]
    hold = u["machineID"].isin(cfg["holdout_machines"])
    # Purge: a snapshot only belongs to a period if its whole label window lies inside it.
    return {
        "train": u[~hold & (u["timestamp"] + hz <= tr_end)],
        "val": u[~hold & (u["timestamp"] >= tr_end) & (u["timestamp"] + hz <= va_end)],
        "test": u[~hold & (u["timestamp"] >= va_end)],
        "holdout_machines": u[hold],
    }


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def train_models(train, cfg):
    y = train["label"]
    lin = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(class_weight="balanced", max_iter=2000))
    models = {"baseline": lin().fit(train[USAGE_FEATURES], y), "logreg": lin().fit(train[FEATURES], y)}
    spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    members = []
    for i in range(cfg["n_ensemble"]):
        boot = train.sample(frac=1.0, replace=True, random_state=cfg["seed"] + i)
        m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                          random_state=cfg["seed"] + i, n_jobs=-1)
        members.append(m.fit(boot[FEATURES], boot["label"]))
    models["xgboost"] = members
    return models


def main():
    cfg = load_config()
    started = datetime.now()
    for d in (PROCESSED, MODELS, REPORTS):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading raw data and building features ...")
    raw = load_raw()
    hourly = hourly_features(raw["telemetry"], raw["errors"], raw["maint"])
    snaps = build_snapshots(hourly, raw["machines"], raw["failures"], cfg["horizon_hours"])
    hourly[["machineID", "datetime", "vibration", "vibration_mean_24h", "segment"]].to_parquet(
        PROCESSED / "hourly_vibration.parquet")

    parts = split(snaps, cfg)
    for k, v in parts.items():
        print(f"  {k:17s} rows={len(v):6d}  positives={int(v['label'].sum()):5d}  "
              f"events={v[v.label == 1].groupby(['machineID', 'fault_date']).ngroups}")
    train, val = parts["train"], parts["val"]

    print("Training models ...")
    models = train_models(train, cfg)
    bundle = {"models": models, "calibrators": {}, "thresholds": {}}
    for name in models:
        s = raw_score(bundle, val, name)
        bundle["calibrators"][name] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, val["label"])
        bundle["thresholds"][name] = best_f1_threshold(val["label"], bundle["calibrators"][name].predict(s))

    k = capacity(cfg["technician_hours_per_day"], cfg["hours_per_inspection"])
    rows = []
    for split_name in ("test", "holdout_machines"):
        df = parts[split_name]
        for name in models:
            p = predict(bundle, df, name)
            base = {"split": split_name, "model": MODEL_NAMES[name], **ranking_metrics(df["label"], p)}
            rows.append({**base, "policy": f"threshold >= {bundle['thresholds'][name]:.2f}",
                         **event_metrics(df, p >= bundle["thresholds"][name])})
            if split_name == "test":  # the technician budget applies to the whole in-service fleet
                rows.append({**base, "policy": f"top-{k}/day (budget {cfg['technician_hours_per_day']}h)",
                             **event_metrics(df, schedule(df, p, k))})
    results = pd.DataFrame(rows)
    results.to_csv(REPORTS / "results.csv", index=False)
    print(results[["split", "model", "policy", "pr_auc", "event_recall", "median_lead_time_h",
                   "false_alarms_per_day"]].round(3).to_string(index=False))

    # FR-04 / AT-03: inspection budget trade-off on the time-ordered test period
    test = parts["test"]
    p_test = predict(bundle, test)
    capacity_tradeoff(test, p_test, range(0, 25, 2), cfg["hours_per_inspection"]).to_csv(
        REPORTS / "capacity_tradeoff.csv", index=False)

    # Error analysis: worst false alarms and missed events
    ex = test.assign(prob=p_test)
    contrib = explain(bundle, ex)
    fa = ex[ex["label"] == 0].nlargest(3, "prob").assign(error_type="false alarm")
    ev = ex[ex["label"] == 1].groupby(["machineID", "fault_date"])["prob"].idxmax()
    missed = ex.loc[ev].nsmallest(3, "prob").assign(error_type="missed event")
    errs = pd.concat([fa, missed])
    errs["top_factors"] = [" | ".join(top_factors(contrib.loc[i], errs.loc[i])) for i in errs.index]
    errs[["error_type", "machineID", "timestamp", "prob", "fault_date", "failed_components", "top_factors"]].to_csv(
        REPORTS / "error_examples.csv", index=False)
    pd.DataFrame(FEATURE_LEDGER).to_csv(REPORTS / "feature_ledger.csv", index=False)

    # Save the versioned bundle
    q = train[FEATURES]
    bundle.update({
        "version": f"v1-h{cfg['horizon_hours']}-{started:%Y%m%d-%H%M}",
        "trained_at": started.isoformat(timespec="seconds"),
        "config": cfg,
        "features": FEATURES,
        "feature_ranges": {"low": q.quantile(0.005).to_dict(), "high": q.quantile(0.995).to_dict()},
        "train_machines": sorted(train["machineID"].unique().tolist()),
        "machines_with_failures": sorted(raw["failures"]["machineID"].unique().tolist()),
        "machines": raw["machines"],
        "period": {"train_end": cfg["train_end"], "val_end": cfg["val_end"],
                   "data_end": str(snaps["timestamp"].max())},
    })
    joblib.dump(bundle, MODELS / "model_bundle.joblib")

    # Scores for the dashboard's offline replay (all snapshots with >= 7 days of history)
    sc = snaps[snaps["operating_hours"] >= 168].copy()
    sc = sc.join(predict_with_uncertainty(bundle, sc))
    sc["baseline_prob"] = predict(bundle, sc, "baseline")
    keep = ["machineID", "timestamp", "model", "age", "operating_hours", "maintenance_event", "label", "fault_date",
            "failed_components", "censoring_flag", "post_fault", "usable", "prob", "prob_low", "prob_high",
            "baseline_prob"] + FEATURES
    sc[list(dict.fromkeys(keep))].to_parquet(MODELS / "scored_snapshots.parquet")

    # Real (not synthetic) sample traces for the "new machine" demo, taken from withheld machines
    sample_dir = ROOT / "data" / "samples"
    sample_dir.mkdir(exist_ok=True)
    hf = raw["failures"][raw["failures"]["machineID"].isin(cfg["holdout_machines"])].sort_values("datetime").iloc[-1]
    no_fail = [m for m in cfg["holdout_machines"] if m not in bundle["machines_with_failures"]]
    cuts = {int(hf["machineID"]): hf["datetime"] - pd.Timedelta(hours=24)}  # ends 1 day before a real failure
    if no_fail:
        cuts[no_fail[0]] = raw["telemetry"]["datetime"].max()
    for mid, cut in cuts.items():
        own = lambda d: d[(d["machineID"] == mid) & (d["datetime"] < cut)].drop(columns="machineID")
        own(raw["telemetry"]).tail(24 * 21).to_csv(sample_dir / f"machine{mid}_trace.csv", index=False)
        own(raw["maint"]).to_csv(sample_dir / f"machine{mid}_maint.csv", index=False)
        own(raw["errors"]).to_csv(sample_dir / f"machine{mid}_errors.csv", index=False)

    # Experiment journal
    xgb_test = results[(results["split"] == "test") & (results["model"] == MODEL_NAMES["xgboost"])].iloc[0]
    log = pd.DataFrame([{"run_at": bundle["trained_at"], "version": bundle["version"], "config": json.dumps(cfg),
                         "train_rows": len(train), "test_pr_auc": round(xgb_test["pr_auc"], 4),
                         "test_event_recall": round(xgb_test["event_recall"], 4),
                         "test_false_alarms_per_day": round(xgb_test["false_alarms_per_day"], 3)}])
    path = REPORTS / "experiment_log.csv"
    log.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"Saved {bundle['version']} in {(datetime.now() - started).seconds}s")


if __name__ == "__main__":
    main()
