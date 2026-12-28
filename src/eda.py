"""EDA and validity checks (T3). Writes reports/eda_summary.json and 3 labelled figures.

Run:  python -m src.eda
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import PROCESSED, REPORTS, load_raw
from .features import SENSORS


def main():
    REPORTS.mkdir(exist_ok=True)
    raw = load_raw()
    tel, maint, fail = raw["telemetry"], raw["maint"], raw["failures"]
    per_machine = tel.groupby("machineID")["datetime"].agg(["min", "max", "count"])
    expected = ((per_machine["max"] - per_machine["min"]) / pd.Timedelta(hours=1) + 1).astype(int)
    fail_maint = fail.merge(maint, left_on=["machineID", "datetime", "failure"],
                            right_on=["machineID", "datetime", "comp"])
    summary = {
        "rows": {k: len(v) for k, v in raw.items()},
        "machines": int(tel["machineID"].nunique()),
        "telemetry_period": [str(tel["datetime"].min()), str(tel["datetime"].max())],
        "missing_values": {k: int(v.isna().sum().sum()) for k, v in raw.items()},
        "missing_hours_total": int((expected - per_machine["count"]).sum()),
        "sensor_stats": tel[SENSORS].describe().round(2).to_dict(),
        "outliers_beyond_4sd": {s: int(((tel[s] - tel[s].mean()).abs() > 4 * tel[s].std()).sum()) for s in SENSORS},
        "failure_records": len(fail),
        "failure_events_machine_time": int(fail.groupby(["machineID", "datetime"]).ngroups),
        "failures_by_component": fail["failure"].value_counts().to_dict(),
        "machines_without_failures": sorted(set(raw["machines"]["machineID"]) - set(fail["machineID"])),
        "failures_with_same_timestamp_maintenance": len(fail_maint),
        "maintenance_before_telemetry_start": int((maint["datetime"] < tel["datetime"].min()).sum()),
        "leakage_note": "Most failures share a timestamp with a replacement record of the same component; "
                        "features therefore only use maintenance strictly before the prediction time.",
    }
    (REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # Figure 1: class imbalance / failures per component per month
    f = fail.assign(month=fail["datetime"].dt.to_period("M").astype(str))
    ax = f.pivot_table(index="month", columns="failure", aggfunc="size", fill_value=0).plot(kind="bar", stacked=True,
                                                                                         figsize=(9, 4))
    ax.set(title="Fig 1. Component failures per month (fleet of 100 machines)", xlabel="Month", ylabel="Failures")
    plt.tight_layout(); plt.savefig(REPORTS / "fig1_failures_per_month.png", dpi=120); plt.close()

    # Figure 2: vibration around a maintenance reset (raw vs reset-aware 24h mean)
    hv = pd.read_parquet(PROCESSED / "hourly_vibration.parquet")
    ev = fail[fail["failure"] == "comp4"].iloc[0]
    w = hv[(hv["machineID"] == ev["machineID"]) & hv["datetime"].between(ev["datetime"] - pd.Timedelta(days=6),
                                                                       ev["datetime"] + pd.Timedelta(days=4))]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(w["datetime"], w["vibration"], lw=0.6, color="0.6", label="hourly vibration")
    ax.plot(w["datetime"], w["vibration_mean_24h"], lw=2, label="24h mean (reset-aware)")
    ax.axvline(ev["datetime"], color="red", ls="--", label="comp4 failure + replacement (reset)")
    ax.set(title=f"Fig 2. Vibration before/after a reset, machine {ev['machineID']}", xlabel="Time",
           ylabel="Vibration")
    ax.legend(); plt.tight_layout(); plt.savefig(REPORTS / "fig2_vibration_reset.png", dpi=120); plt.close()

    # Figure 3: sensor distributions
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for a, s in zip(axes, SENSORS):
        a.hist(tel[s], bins=60, color="steelblue"); a.set(title=s, xlabel=s, ylabel="hours")
    fig.suptitle("Fig 3. Distribution of hourly sensor readings (all machines, 2015)")
    plt.tight_layout(); plt.savefig(REPORTS / "fig3_sensor_distributions.png", dpi=120); plt.close()
    print(json.dumps({k: summary[k] for k in ("rows", "missing_values", "missing_hours_total",
                                              "failure_events_machine_time", "machines_without_failures")}, indent=1))


if __name__ == "__main__":
    main()
