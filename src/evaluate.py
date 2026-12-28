"""Event-level metrics and the technician-hours inspection scheduler (FR-03, FR-04)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


def event_metrics(df, alert):
    """df: usable snapshots with machineID, timestamp, label, fault_date. alert: boolean array.

    * event recall: share of failure events with >= 1 alert inside their warning window
    * lead time: hours from the first alert in the window to the failure
    * false alarms/day: alerts on snapshots with no failure in the horizon, per calendar day
    """
    df = df.assign(alert=np.asarray(alert, dtype=bool))
    pos = df[df["label"] == 1]
    events = pos.groupby(["machineID", "fault_date"])
    caught = events["alert"].any()
    first_alert = pos[pos["alert"]].groupby(["machineID", "fault_date"])["timestamp"].min()
    lead = (first_alert.index.get_level_values("fault_date") - first_alert.values) / pd.Timedelta(hours=1)
    n_days = max(df["timestamp"].dt.normalize().nunique(), 1)
    false_alarms = int((df["alert"] & (df["label"] == 0)).sum())
    n_alerts = int(df["alert"].sum())
    return {
        "events": int(len(caught)),
        "events_caught": int(caught.sum()),
        "events_missed": int(len(caught) - caught.sum()),
        "event_recall": float(caught.mean()) if len(caught) else float("nan"),
        "median_lead_time_h": float(np.median(lead)) if len(lead) else float("nan"),
        "alerts": n_alerts,
        "alert_precision": float((n_alerts - false_alarms) / n_alerts) if n_alerts else float("nan"),
        "false_alarms_per_day": false_alarms / n_days,
    }


def ranking_metrics(y, p):
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def capacity(tech_hours, hours_per_inspection):
    return int(tech_hours // hours_per_inspection) if hours_per_inspection > 0 else 0


def schedule(df, score, n_slots, min_score=0.0):
    """Each day inspect the n_slots highest-risk machines whose score >= min_score."""
    d = df.assign(_s=np.asarray(score))
    d = d[d["_s"] >= min_score].sort_values("_s", ascending=False)
    chosen = d.groupby("timestamp").head(n_slots).index
    return df.index.isin(chosen)


def capacity_tradeoff(df, score, hours_options, hours_per_inspection, min_score=0.0):
    rows = []
    for h in hours_options:
        k = capacity(h, hours_per_inspection)
        m = event_metrics(df, schedule(df, score, k, min_score))
        rows.append({"technician_hours": h, "inspections_per_day": k, **m})
    return pd.DataFrame(rows)
