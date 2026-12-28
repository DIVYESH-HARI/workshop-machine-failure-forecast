# Data source manifest

## Dataset
**Microsoft Azure Predictive Maintenance dataset** (the "Azure AI Gallery predictive-maintenance" benchmark).
It is a documented public benchmark: Microsoft published it with its predictive-maintenance modelling guide.
It records 100 machines over 2015 (hourly telemetry, error logs, maintenance and failure records, machine register).
Microsoft built the data to mimic real fleet logs; this project did not generate it.

| File (`data/raw/`, kept unchanged) | Rows | Columns |
|---|---|---|
| PdM_telemetry.csv | 876,100 | datetime, machineID, volt, rotate, pressure, vibration |
| PdM_errors.csv | 3,919 | datetime, machineID, errorID |
| PdM_maint.csv | 3,286 | datetime, machineID, comp |
| PdM_failures.csv | 761 | datetime, machineID, failure |
| PdM_machines.csv | 100 | machineID, model, age |

- **Downloaded from:** https://github.com/ashishpatel26/predictive_maintenance_using_machine-learning_microsoft_casestudy (folder `data/`), on 2026-12-28.
  The original Microsoft blob (`azuremlsampleexperiments.blob.core.windows.net/datasets/`) no longer resolves.
- **Other mirror:** Kaggle, `arnabbiswas1/microsoft-azure-predictive-maintenance`.
- **Licence:** no licence file comes with the mirror. Microsoft released the data as a public sample for education.
  **Confirm the permission statement with your mentor before you submit.**

## Mapping to the required schema (SRS section 05)
| Required field | Source in this dataset |
|---|---|
| machine_id | `machineID` |
| timestamp | `datetime` (hourly), with predictions made daily at 06:00 |
| operating_hours | hours of telemetry observed so far (`operating_hours`) |
| temperature | **not in this dataset.** Voltage and pressure are used as the extra sensor streams instead. |
| vibration | `vibration` |
| load | `rotate` (rotation speed) is used as the load proxy |
| maintenance_event | `PdM_maint.csv`, plus the flag `maintenance_event` (maintenance in the last 24 h) |
| fault_date | `PdM_failures.csv`, i.e. the next failure after each snapshot (`fault_date`) |
| censoring_flag | 1 when the horizon runs past the end of the data, so the outcome is unknown |

## Schema fixes (see `src/data.py`)
- Quoted categorical values (`"comp1"`, `"model3"`) are stripped. Timestamps are parsed.
- Duplicate (machine, hour) telemetry rows are dropped. There were none.
- Several components failing at the same timestamp count as **one** failure event (761 records give 719 events).
