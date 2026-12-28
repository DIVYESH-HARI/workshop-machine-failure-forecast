"""Leakage-safe feature engineering and fault labelling.

Timing convention (NFR-01 / CP-2):
* A prediction is made at snapshot time ``t`` (daily, 06:00).
* Features only use records with timestamp < t (telemetry up to t-1h, errors up to t-1h,
  maintenance strictly before t). Maintenance done *at* t (often the post-failure repair) is never seen.
* Label = 1 if a failure occurs in the window (t, t + horizon].

Maintenance reset (FR-01 / AT-01): every maintenance event starts a new "reset segment".
Rolling sensor windows never cross a segment boundary, so readings from before a component
replacement cannot leak into the post-maintenance state.
"""
import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
SENSORS = ["volt", "rotate", "pressure", "vibration"]
ERRORS = [f"error{i}" for i in range(1, 6)]
COMPS = [f"comp{i}" for i in range(1, 5)]
MACHINE_MODELS = [f"model{i}" for i in range(1, 5)]

SENSOR_FEATS = [f"{s}_{k}" for s in SENSORS for k in ("mean_24h", "std_24h", "mean_7d")]
RESET_FEATS = ["vib_since_reset_mean", "vib_reset_shift", "hours_since_any_maint"]
ERROR_FEATS = [f"{e}_24h" for e in ERRORS]
COMP_FEATS = [f"{c}_hours_since_replace" for c in COMPS]
MACHINE_FEATS = ["age"] + [f"is_{m}" for m in MACHINE_MODELS]

FEATURES = SENSOR_FEATS + RESET_FEATS + ERROR_FEATS + COMP_FEATS + MACHINE_FEATS
USAGE_FEATURES = ["age", "hours_since_any_maint"] + COMP_FEATS  # usage-age baseline inputs

FEATURE_LEDGER = (
    [dict(feature=f, source="telemetry", window="24h / 7d rolling, ends at t-1h",
          reset_aware="yes", available_at_prediction="yes") for f in SENSOR_FEATS]
    + [dict(feature="vib_since_reset_mean", source="telemetry", window="since last maintenance, ends t-1h",
            reset_aware="yes", available_at_prediction="yes"),
       dict(feature="vib_reset_shift", source="telemetry", window="24h mean minus since-reset mean",
            reset_aware="yes", available_at_prediction="yes"),
       dict(feature="hours_since_any_maint", source="maintenance", window="maintenance strictly before t",
            reset_aware="defines reset", available_at_prediction="yes")]
    + [dict(feature=f, source="error log", window="24h count, ends t-1h", reset_aware="no",
            available_at_prediction="yes") for f in ERROR_FEATS]
    + [dict(feature=f, source="maintenance", window="replacement strictly before t", reset_aware="defines reset",
            available_at_prediction="yes") for f in COMP_FEATS]
    + [dict(feature=f, source="machine register", window="static", reset_aware="no",
            available_at_prediction="yes") for f in MACHINE_FEATS]
    + [dict(feature="maintenance at t / failure records", source="maintenance / failures",
            window="at or after t", reset_aware="-", available_at_prediction="NO - excluded (post-fault)")]
)


def _grouped_rolling(df, keys, col, window, min_periods, how):
    r = df.groupby(keys, sort=False)[col].rolling(window, min_periods=min_periods)
    return getattr(r, how)().reset_index(level=list(range(len(keys))), drop=True)


def hourly_features(tel, errors, maint):
    """Features describing each machine's state *after* observing hour ``datetime``."""
    t = tel.sort_values("datetime")
    ev = maint[["machineID", "datetime"]].drop_duplicates().sort_values(["machineID", "datetime"])
    ev["segment"] = ev.groupby("machineID").cumcount() + 1
    ev["last_maint"] = ev["datetime"]
    t = pd.merge_asof(t, ev.sort_values("datetime"), on="datetime", by="machineID", direction="backward")
    for c in COMPS:
        mc = (maint.loc[maint["comp"] == c, ["machineID", "datetime"]]
              .rename(columns={"datetime": f"last_{c}"}).sort_values(f"last_{c}"))
        t = pd.merge_asof(t, mc, left_on="datetime", right_on=f"last_{c}", by="machineID", direction="backward")
    t = t.sort_values(["machineID", "datetime"]).reset_index(drop=True)
    t["segment"] = t["segment"].fillna(0).astype(int)

    seg = ["machineID", "segment"]
    for s in SENSORS:  # reset-aware windows: never cross a maintenance boundary
        t[f"{s}_mean_24h"] = _grouped_rolling(t, seg, s, 24, 6, "mean")
        t[f"{s}_std_24h"] = _grouped_rolling(t, seg, s, 24, 6, "std")
        t[f"{s}_mean_7d"] = _grouped_rolling(t, seg, s, 168, 24, "mean")
    g = t.groupby(seg, sort=False)
    t["vib_since_reset_mean"] = g["vibration"].cumsum() / (g.cumcount() + 1)
    t["vib_reset_shift"] = t["vibration_mean_24h"] - t["vib_since_reset_mean"]

    nxt = t["datetime"] + HOUR  # the snapshot time this row feeds
    t["hours_since_any_maint"] = (nxt - t["last_maint"]) / HOUR
    for c in COMPS:
        t[f"{c}_hours_since_replace"] = (nxt - t[f"last_{c}"]) / HOUR
    t["operating_hours"] = t.groupby("machineID").cumcount() + 1

    if len(errors):
        e = (errors.assign(n=1).pivot_table(index=["machineID", "datetime"], columns="errorID",
                                             values="n", aggfunc="sum", fill_value=0)
             .reindex(columns=ERRORS, fill_value=0).reset_index())
        t = t.merge(e, on=["machineID", "datetime"], how="left")
    for err in ERRORS:
        t[err] = t[err].fillna(0) if err in t else 0.0
        t[f"{err}_24h"] = _grouped_rolling(t, ["machineID"], err, 24, 1, "sum")
    return t


def build_snapshots(hourly, machines, failures=None, horizon_hours=48, end_time=None, last_only=False):
    """Turn hourly state into prediction snapshots (daily at 06:00, or the latest hour only)."""
    if last_only:
        s = hourly.groupby("machineID").tail(1).copy()
    else:
        s = hourly[hourly["datetime"].dt.hour == 5].copy()
    s["timestamp"] = s["datetime"] + HOUR
    s = s.merge(machines[["machineID", "model", "age"]], on="machineID", how="left")
    for m in MACHINE_MODELS:
        s[f"is_{m}"] = (s["model"] == m).astype(float)
    s["maintenance_event"] = (s["hours_since_any_maint"] <= 24).astype(int)

    if failures is not None:
        hz = pd.Timedelta(hours=horizon_hours)
        ev = (failures.groupby(["machineID", "datetime"])["failure"]
              .agg(lambda x: ",".join(sorted(set(x)))).reset_index()
              .rename(columns={"datetime": "fault_date", "failure": "failed_components"}))
        s = s.sort_values("timestamp")
        s = pd.merge_asof(s, ev.sort_values("fault_date"), left_on="timestamp", right_on="fault_date",
                          by="machineID", direction="forward", allow_exact_matches=False)
        prev = ev.rename(columns={"fault_date": "prev_fault"})[["machineID", "prev_fault"]].sort_values("prev_fault")
        s = pd.merge_asof(s, prev, left_on="timestamp", right_on="prev_fault", by="machineID", direction="backward")
        end_time = end_time or hourly["datetime"].max() + HOUR
        s["label"] = (s["fault_date"] <= s["timestamp"] + hz).astype(int)
        # Right-censoring: the full horizon is not observable before the data ends.
        s["censoring_flag"] = ((s["label"] == 0) & (s["timestamp"] + hz > end_time)).astype(int)
        # Post-fault exclusion: a failure in the last 24h means the window holds fault/repair readings.
        s["post_fault"] = (s["prev_fault"] > s["timestamp"] - pd.Timedelta(hours=24)).astype(int)
        s["usable"] = ((s["censoring_flag"] == 0) & (s["post_fault"] == 0) & (s["operating_hours"] >= 168)).astype(int)
    return s.sort_values(["machineID", "timestamp"]).reset_index(drop=True)
