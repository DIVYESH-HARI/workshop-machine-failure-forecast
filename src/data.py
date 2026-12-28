"""Load the raw Microsoft Azure Predictive Maintenance files (kept unchanged in data/raw)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def load_config(path=ROOT / "config.json"):
    with open(path) as f:
        return json.load(f)


def load_raw():
    """Return the five raw tables with parsed timestamps and consistent column names."""
    read = lambda name: pd.read_csv(RAW / f"{name}.csv")
    tel = read("PdM_telemetry")
    errors = read("PdM_errors")
    maint = read("PdM_maint")
    failures = read("PdM_failures")
    machines = read("PdM_machines")
    for df in (tel, errors, maint, failures):
        df["datetime"] = pd.to_datetime(df["datetime"])
    # Schema fixes: the raw files mix quoted / unquoted categorical values; normalise them.
    errors["errorID"] = errors["errorID"].str.strip()
    maint["comp"] = maint["comp"].str.strip()
    failures["failure"] = failures["failure"].str.strip()
    machines["model"] = machines["model"].str.strip()
    tel = tel.drop_duplicates(["machineID", "datetime"]).sort_values(["machineID", "datetime"])
    return dict(telemetry=tel, errors=errors, maint=maint, failures=failures, machines=machines)
