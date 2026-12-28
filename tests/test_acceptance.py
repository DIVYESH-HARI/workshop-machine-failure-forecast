"""Acceptance tests (AT-01..AT-03) plus leakage / censoring checks, on the real dataset.

Run:  python -m pytest -v   (after `python -m src.train`)
"""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.data import MODELS, REPORTS, ROOT, load_config, load_raw
from src.evaluate import capacity, capacity_tradeoff, schedule
from src.features import build_snapshots, hourly_features
from src.model import applicability, predict_with_uncertainty

H = pd.Timedelta(hours=1)
FAIL_T = pd.Timestamp("2015-01-05 06:00")  # real comp4 failure + replacement on machine 1


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def m1(raw):
    sel = {k: v[v["machineID"] == 1] if "machineID" in v else v for k, v in raw.items()}
    hourly = hourly_features(sel["telemetry"], sel["errors"], sel["maint"])
    snaps = build_snapshots(hourly, raw["machines"], sel["failures"], horizon_hours=48)
    return sel, hourly.set_index("datetime"), snaps.set_index("timestamp")


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(MODELS / "model_bundle.joblib")


# ------------------------------------------------------------------ AT-01
def test_at01_rolling_windows_restart_at_maintenance(m1):
    _, h, _ = m1
    assert h.loc[FAIL_T, "segment"] == h.loc[FAIL_T - H, "segment"] + 1  # reset boundary detected
    assert np.isnan(h.loc[FAIL_T + 2 * H, "vibration_mean_24h"])  # too few post-reset readings yet
    after = h.loc[FAIL_T: FAIL_T + 23 * H, "vibration"]
    assert h.loc[FAIL_T + 23 * H, "vibration_mean_24h"] == pytest.approx(after.mean())  # no pre-reset readings
    assert h.loc[FAIL_T + 23 * H, "vib_since_reset_mean"] == pytest.approx(after.mean())


def test_at01_pre_reset_spike_does_not_leak_after_reset(m1):
    _, h, _ = m1
    before = h.loc[FAIL_T - 24 * H: FAIL_T - H, "vibration"].mean()
    after = h.loc[FAIL_T + 23 * H, "vibration_mean_24h"]
    assert before > after + 5  # the pre-failure vibration surge is gone once the component is replaced


# ------------------------------------------------------------------ NFR-01 / CP-2 leakage
def test_no_post_fault_information_in_features(m1):
    sel, _, s = m1
    # the snapshot taken at the failure time must not see the replacement made at that time
    assert s.loc[FAIL_T, "comp4_hours_since_replace"] > 24
    # changing every reading at/after t must not change the features at t
    t = pd.Timestamp("2015-03-01 06:00")
    tel = sel["telemetry"].copy()
    tel.loc[tel["datetime"] >= t, ["volt", "rotate", "pressure", "vibration"]] *= 10
    s2 = build_snapshots(hourly_features(tel, sel["errors"], sel["maint"]), load_raw()["machines"]).set_index(
        "timestamp")
    from src.features import FEATURES
    pd.testing.assert_series_equal(s.loc[t, FEATURES].astype(float), s2.loc[t, FEATURES].astype(float))


def test_labels_horizon_and_censoring(m1):
    _, _, s = m1
    assert s.loc[FAIL_T - 24 * H, "label"] == 1 and s.loc[FAIL_T - 48 * H, "label"] == 1
    assert s.loc[FAIL_T - 72 * H, "label"] == 0
    assert s.loc[FAIL_T, "post_fault"] == 1 and s.loc[FAIL_T, "usable"] == 0
    last = s.index.max()
    assert s.loc[last, "censoring_flag"] == 1 or s.loc[last, "label"] == 1


# ------------------------------------------------------------------ AT-02
def test_at02_new_machine_without_history_reports_limits(bundle):
    tr = pd.read_csv(ROOT / "data" / "samples" / "machine6_trace.csv", parse_dates=["datetime"]).head(48)
    tr["machineID"] = -1
    empty_m = pd.DataFrame({"machineID": pd.Series(dtype="int64"), "datetime": pd.Series(dtype="datetime64[ns]"),
                            "comp": pd.Series(dtype=str)})
    empty_e = pd.DataFrame(columns=["machineID", "datetime", "errorID"])
    snap = build_snapshots(hourly_features(tr, empty_e, empty_m),
                           pd.DataFrame([{"machineID": -1, "model": "model2", "age": 3}]), last_only=True)
    notes = " ".join(applicability(bundle, snap.iloc[0].to_dict()))
    assert "not in the training population" in notes
    assert "No recorded failure history" in notes
    assert "< 7 days" in notes and "component age unknown" in notes
    p = predict_with_uncertainty(bundle, snap).iloc[0]
    assert 0 <= p.prob_low <= p.prob <= p.prob_high <= 1  # still returns a bounded estimate


# ------------------------------------------------------------------ AT-03
def test_at03_reduced_technician_capacity_recalculates_policy():
    cfg = load_config()
    sc = pd.read_parquet(MODELS / "scored_snapshots.parquet")
    test = sc[(sc["timestamp"] >= cfg["val_end"]) & (sc["usable"] == 1)].reset_index(drop=True)
    full = capacity(8, cfg["hours_per_inspection"])
    reduced = capacity(4, cfg["hours_per_inspection"])
    assert reduced < full
    sel = schedule(test, test["prob"].values, reduced)
    assert test[sel].groupby("timestamp").size().max() <= reduced  # never over-books technicians
    tr = capacity_tradeoff(test, test["prob"].values, [8, 4, 0], cfg["hours_per_inspection"]).set_index(
        "technician_hours")
    assert tr.loc[4, "events_missed"] >= tr.loc[8, "events_missed"]  # missed-event trade-off is reported
    assert tr.loc[0, "events_caught"] == 0


# ------------------------------------------------------------------ FR-02 / T6
def test_model_beats_usage_age_baseline_and_is_versioned(bundle):
    res = pd.read_csv(REPORTS / "results.csv")
    t = res[res["split"] == "test"].groupby("model")["pr_auc"].first()
    assert t["XGBoost bootstrap ensemble"] > t["Usage-age baseline (LogReg)"]
    assert bundle["version"].startswith("v1-h")
