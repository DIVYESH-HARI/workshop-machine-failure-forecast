"""Workshop Machine Failure Forecaster - inspection dashboard.

Run:  streamlit run app.py   (or double-click start.bat)
"""
from datetime import datetime

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data import MODELS, PROCESSED, RAW, REPORTS, ROOT
from src.evaluate import capacity, capacity_tradeoff
from src.features import build_snapshots, hourly_features
from src.model import LABELS, applicability, explain, predict_with_uncertainty, top_factors

st.set_page_config(page_title="Machine Failure Forecaster", page_icon="🛠️", layout="wide")
AUDIT = ROOT / "data" / "audit_log.csv"
SENSOR_COLS = ["volt", "rotate", "pressure", "vibration"]
RED, AMBER, GREEN, BLUE, SLATE = "#DC2626", "#D97706", "#16A34A", "#2563EB", "#64748B"
ACTIONS = ["Accept inspection", "Dismiss (override)", "Force inspection (override)",
           "Inspected - no fault found", "Inspected - fault found"]

st.html("""<style>
.block-container {padding-top: 4.6rem; max-width: 1320px;}
.hero {background: linear-gradient(120deg, #0B1B3F 0%, #1E3A8A 60%, #2563EB 100%); color: #fff;
       border-radius: 18px; padding: 22px 28px; margin-bottom: 6px; box-shadow: 0 8px 24px rgba(30,58,138,.18);}
.hero h1 {font-size: 1.65rem; margin: 0; color: #fff; font-weight: 700; padding: 0;}
.hero p {margin: 4px 0 0; color: #C7D2FE; font-size: .95rem;}
.chip {display: inline-block; padding: 3px 11px; border-radius: 999px; background: rgba(255,255,255,.14);
       color: #E0E7FF; font-size: .76rem; margin: 12px 6px 0 0; border: 1px solid rgba(255,255,255,.18);}
.kpi {background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 18px;
      box-shadow: 0 1px 3px rgba(15,23,42,.05); border-top: 4px solid var(--c, #2563EB); height: 100%;}
.kpi .l {color: #64748B; font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600;}
.kpi .v {font-size: 1.9rem; font-weight: 750; color: #0F172A; line-height: 1.2; margin-top: 4px;}
.kpi .s {font-size: .8rem; color: #64748B;}
.badge {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 650;
        margin-right: 6px; white-space: nowrap;}
.b-high {background: #FEE2E2; color: #B91C1C;} .b-med {background: #FEF3C7; color: #B45309;}
.b-low {background: #DCFCE7; color: #15803D;} .b-info {background: #E0E7FF; color: #3730A3;}
.b-muted {background: #F1F5F9; color: #475569;}
.mrow {display: flex; align-items: center; gap: 14px;}
.rank {width: 34px; height: 34px; border-radius: 50%; background: #EEF2FF; color: #3730A3; font-weight: 700;
       display: flex; align-items: center; justify-content: center; flex-shrink: 0;}
.mname {font-size: 1.08rem; font-weight: 700; color: #0F172A;}
.msub {font-size: .8rem; color: #64748B;}
.pct {font-size: 1.6rem; font-weight: 750; text-align: right; line-height: 1.1;}
.bar {position: relative; height: 8px; background: #F1F5F9; border-radius: 6px; margin-top: 10px;}
.bar .rg {position: absolute; height: 8px; border-radius: 6px; opacity: .28;}
.bar .pt {position: absolute; top: -4px; width: 4px; height: 16px; border-radius: 2px;}
.small {font-size: .82rem; color: #475569;}
.section {font-size: 1.12rem; font-weight: 700; color: #0F172A; margin: 18px 0 2px;}
.note {font-size: .84rem; color: #64748B; margin-bottom: 6px;}
[class*="st-key-card"] {background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 18px;
       box-shadow: 0 1px 3px rgba(15,23,42,.05);}
</style>""")


# ---------------------------------------------------------------- data
@st.cache_resource
def load_bundle():
    return joblib.load(MODELS / "model_bundle.joblib")


@st.cache_data
def load_scores():
    return pd.read_parquet(MODELS / "scored_snapshots.parquet")


@st.cache_data
def load_events():
    """Only the small maintenance and failure logs (the 79 MB telemetry file is not needed here)."""
    maint = pd.read_csv(RAW / "PdM_maint.csv", parse_dates=["datetime"])
    fails = pd.read_csv(RAW / "PdM_failures.csv", parse_dates=["datetime"])
    maint["comp"], fails["failure"] = maint["comp"].str.strip(), fails["failure"].str.strip()
    return maint, fails


@st.cache_data
def load_vibration(machine_id):
    return pd.read_parquet(PROCESSED / "hourly_vibration.parquet", filters=[("machineID", "==", machine_id)])


def read_audit():
    if AUDIT.exists():
        return pd.read_csv(AUDIT, parse_dates=["replay_date"])
    return pd.DataFrame(columns=["logged_at", "replay_date", "machineID", "action", "reason", "user", "risk",
                                 "model_version"])


def write_audit(entry):
    pd.DataFrame([entry]).to_csv(AUDIT, mode="a", header=not AUDIT.exists(), index=False)


try:
    bundle, scores = load_bundle(), load_scores()
except FileNotFoundError:
    st.error("No trained model found. Run `python -m src.train` (or start.bat) first, then reload this page.")
    st.stop()

cfg = bundle["config"]
H = cfg["horizon_hours"]
THRESH = bundle["thresholds"]["xgboost"]
VAL_END = pd.Timestamp(bundle["period"]["val_end"])
REPLAY_DATES = sorted(pd.to_datetime(scores.loc[scores["timestamp"] >= VAL_END, "timestamp"].unique()))


# ---------------------------------------------------------------- ui helpers
def hero(title, subtitle):
    st.html(f"""<div class="hero"><h1>{title}</h1><p>{subtitle}</p>
      <span class="chip">● Offline replay · historical 2015 data</span>
      <span class="chip">Recommends inspections only · no machine control</span>
      <span class="chip">Fault horizon {H} h</span><span class="chip">Model {bundle['version']}</span></div>""")


def kpi(col, label, value, sub="", color=BLUE):
    col.html(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div><div class="v">{value}</div>'
             f'<div class="s">{sub}</div></div>')


def level(p):
    if p >= 0.6:
        return "High", "b-high", RED
    if p >= THRESH:
        return "Elevated", "b-med", AMBER
    return "Low", "b-low", GREEN


def badge(text, cls):
    return f'<span class="badge {cls}">{text}</span>'


def section(title, note=""):
    st.html(f'<div class="section">{title}</div>' + (f'<div class="note">{note}</div>' if note else ""))


def style_fig(fig, height=320):
    fig.update_layout(height=height, template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=8, r=8, t=30, b=8),
                      font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor="#EEF2F7", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    return fig


def factor_chart(contrib_row, k=6):
    top = contrib_row.reindex(contrib_row.abs().sort_values(ascending=False).index)[:k][::-1]
    fig = go.Figure(go.Bar(x=top.values, y=[LABELS.get(f, f) for f in top.index], orientation="h",
                           marker_color=[RED if v > 0 else BLUE for v in top.values],
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig = style_fig(fig, 240)
    fig.update_layout(title=dict(text="Why this score? (red raises risk, blue lowers it)", font=dict(size=13)),
                      xaxis_title=None, showlegend=False)
    return fig


def outcome_badge(r):
    if r.censoring_flag:
        return badge("Outcome unknown (data ends)", "b-muted")
    if r.label == 1:
        lead = (r.fault_date - r.timestamp) / pd.Timedelta(hours=1)
        return badge(f"Replay: {r.failed_components} failed {r.fault_date:%d %b} · lead {lead:.0f} h", "b-high")
    return badge(f"Replay: no fault within {H} h", "b-low")


def risk_bar(r, color):
    lo, hi, p = r.prob_low * 100, r.prob_high * 100, r.prob * 100
    return (f'<div class="bar"><div class="rg" style="left:{lo:.1f}%;width:{max(hi - lo, 1):.1f}%;background:{color}">'
            f'</div><div class="pt" style="left:calc({p:.1f}% - 2px);background:{color}"></div></div>')


def action_popover(container, machine, day, risk, key, default=0, label="Log action"):
    with container.popover(label, use_container_width=True):
        with st.form(f"form_{key}", border=False):
            action = st.selectbox("Action", ACTIONS, index=default, key=f"a_{key}")
            reason = st.text_input("Reason (required for overrides)", key=f"r_{key}")
            user = st.text_input("Technician", "tech-1", key=f"u_{key}")
            if st.form_submit_button("Save to audit log", type="primary", use_container_width=True):
                if "override" in action and not reason.strip():
                    st.error("Please give a reason for the override.")
                else:
                    write_audit({"logged_at": datetime.now().isoformat(timespec="seconds"), "replay_date": day,
                                 "machineID": machine, "action": action, "reason": reason.strip(), "user": user,
                                 "risk": round(float(risk), 3), "model_version": bundle["version"]})
                    st.toast(f"Logged: {action} · machine {machine}", icon="✅")
                    st.rerun()


# ================================================================ pages
def dashboard():
    hero("Inspection dashboard", "Which machines should technicians inspect today, and what does the budget cost?")

    if "day" not in st.session_state:
        st.session_state.day = REPLAY_DATES[0].date()

    def shift(n):
        dates = [d.date() for d in REPLAY_DATES]
        i = dates.index(st.session_state.day) if st.session_state.day in dates else 0
        st.session_state.day = dates[min(max(i + n, 0), len(dates) - 1)]

    with st.container(key="card_controls"):
        c0, c1, c2, c3, c4 = st.columns([1.15, 2.2, 1.2, 1.2, 2.2], vertical_alignment="bottom")
        with c0:
            b1, b2 = st.columns(2)
            b1.button("◀", on_click=shift, args=(-1,), help="Previous day", use_container_width=True)
            b2.button("▶", on_click=shift, args=(1,), help="Next day", use_container_width=True)
        c1.date_input("Replay date (06:00)", key="day", min_value=REPLAY_DATES[0].date(),
                      max_value=REPLAY_DATES[-1].date(), format="DD/MM/YYYY")
        tech_hours = c2.number_input("Technician hours / day", 0.0, 24.0, float(cfg["technician_hours_per_day"]),
                                     0.5)
        per_insp = c3.number_input("Hours per inspection", 0.5, 8.0, float(cfg["hours_per_inspection"]), 0.5)
        floor_opt = c4.segmented_control("Schedule machines with risk ≥", ["Any", "10%", "25%", "50%"],
                                         default="10%")
    min_risk = 0.0 if floor_opt in (None, "Any") else int(floor_opt[:-1]) / 100
    day = pd.Timestamp(st.session_state.day) + pd.Timedelta(hours=6)
    k = capacity(tech_hours, per_insp)

    today = scores[scores["timestamp"] == day].set_index("machineID")
    log = read_audit()
    acts = log[log["replay_date"] == day].drop_duplicates("machineID", keep="last")
    dismissed = set(acts.loc[acts["action"] == "Dismiss (override)", "machineID"])
    forced = [m for m in acts.loc[acts["action"] == "Force inspection (override)", "machineID"] if m in today.index]
    pool = today.drop(index=[m for m in dismissed | set(forced) if m in today.index])
    pool = pool[pool["prob"] >= min_risk].sort_values("prob", ascending=False)
    plan_ids = (forced + pool.index.tolist())[:k]
    flagged = today[today["prob"] >= THRESH]
    waiting = [m for m in flagged.sort_values("prob", ascending=False).index
               if m not in plan_ids and m not in dismissed]

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Machines monitored", len(today), f"snapshot {day:%d %b %Y, %H:%M}", SLATE)
    kpi(k2, "Inspection slots", k, f"{tech_hours:g} h ÷ {per_insp:g} h each", BLUE)
    kpi(k3, "Above alert threshold", len(flagged), f"risk ≥ {THRESH:.0%} in the next {H} h", AMBER)
    kpi(k4, "Flagged, no slot", len(waiting), "capacity shortfall" if waiting else "all flagged machines covered",
        RED if waiting else GREEN)

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        section(f"Recommended inspections · {day:%A %d %b}",
                f"Highest-risk machines first, up to {k} slots. Inspect before "
                f"{day + pd.Timedelta(hours=H):%d %b %H:%M}.")
        if not plan_ids:
            st.info("No inspections scheduled: there is no technician time, or no machine is above the minimum risk.")
        plan = today.loc[plan_ids]
        contrib = explain(bundle, plan) if len(plan) else None
        for i, m in enumerate(plan_ids, 1):
            r = plan.loc[m]
            lvl, cls, color = level(r.prob)
            notes = applicability(bundle, r.to_dict() | {"machineID": m})
            with st.container(key=f"card_m{m}"):
                a, b = st.columns([3, 1], vertical_alignment="center")
                tags = badge(lvl + " risk", cls) + (badge("Limited applicability", "b-muted") if notes else
                                                    badge("Within validated range", "b-info"))
                if m in forced:
                    tags += badge("Forced by technician", "b-info")
                a.html(f'<div class="mrow"><div class="rank">{i}</div><div><div class="mname">Machine {m}</div>'
                       f'<div class="msub">{r.model} · {r.age} years old · {int(r.operating_hours):,} h logged</div>'
                       f'</div></div><div style="margin-top:8px">{tags}</div>')
                b.html(f'<div class="pct" style="color:{color}">{r.prob:.0%}</div>'
                       f'<div class="msub" style="text-align:right">range {r.prob_low:.0%}–{r.prob_high:.0%}</div>')
                st.html(risk_bar(r, color) + f'<div class="small" style="margin-top:10px">🔎 '
                        f'{top_factors(contrib.loc[m], r, 1)[0]}</div>'
                        f'<div style="margin-top:8px">{outcome_badge(r)}</div>')
                d1, d2 = st.columns([3, 1], vertical_alignment="center")
                with d1.expander("Details: key factors and limits"):
                    st.plotly_chart(factor_chart(contrib.loc[m]), key=f"f{m}", config={"displayModeBar": False})
                    st.markdown("**Applicability limits**\n" + ("\n".join(f"- {n}" for n in notes) if notes
                                                              else "\n- Inputs are within the validated range."))
                action_popover(d2, m, day, r.prob, f"p{m}")

    with right:
        section("Waiting list", "Above the alert threshold but no technician slot left.")
        if not waiting:
            st.success("Every flagged machine has a slot.")
        for m in waiting[:8]:
            r = today.loc[m]
            lvl, cls, color = level(r.prob)
            with st.container(key=f"card_w{m}"):
                a, b = st.columns([2, 1.3], vertical_alignment="center")
                a.html(f'<div class="mname">Machine {m} <span class="badge {cls}">{r.prob:.0%}</span></div>'
                       f'<div class="msub">{r.model} · {r.age} y</div>')
                action_popover(b, m, day, r.prob, f"w{m}", default=2, label="Override")
        if dismissed:
            st.caption("Dismissed today: " + ", ".join(f"machine {m}" for m in sorted(dismissed)))

        section("Fleet risk today")
        top = today.sort_values("prob", ascending=False).head(12)[::-1]
        fig = go.Figure(go.Bar(x=top["prob"], y=[f"M{m}" for m in top.index], orientation="h",
                               marker_color=[level(p)[2] for p in top["prob"]],
                               hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
        fig.add_vline(x=THRESH, line_dash="dot", line_color=SLATE)
        style_fig(fig, 330).update_layout(xaxis=dict(tickformat=".0%", range=[0, 1]), margin=dict(t=10))
        st.plotly_chart(fig, config={"displayModeBar": False})

    section("What does the technician budget cost?",
            "Nov–Dec 2015 test period: missed failures and false alarms for each daily budget, same policy as above.")
    test = scores[(scores["timestamp"] >= VAL_END) & (scores["usable"] == 1)].reset_index(drop=True)
    tr = cached_tradeoff(per_insp, min_risk)
    cur = capacity_tradeoff(test, test["prob"].values, [tech_hours], per_insp, min_risk).iloc[0]
    with st.container(key="card_tradeoff"):
        g1, g2 = st.columns([2.3, 1], gap="large", vertical_alignment="center")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=tr["technician_hours"], y=tr["events_missed"], name="Missed failures",
                    marker_color=["#F87171" if h != tech_hours else RED for h in tr["technician_hours"]])
        fig.add_scatter(x=tr["technician_hours"], y=tr["false_alarms_per_day"], name="False alarms / day",
                        secondary_y=True, line=dict(color=BLUE, width=3), mode="lines+markers")
        fig.add_vline(x=tech_hours, line_dash="dash", line_color="#0F172A", annotation_text="your budget")
        style_fig(fig, 300).update_layout(xaxis_title="technician hours per day")
        fig.update_yaxes(title_text="missed failures", secondary_y=False)
        fig.update_yaxes(title_text="false alarms / day", secondary_y=True, showgrid=False)
        g1.plotly_chart(fig, config={"displayModeBar": False})
        with g2:
            kpi(st, "Failures caught", f"{int(cur.events_caught)} / {int(cur.events)}",
                f"{cur.event_recall:.0%} event recall", GREEN)
            st.write("")
            kpi(st, "Missed failures", int(cur.events_missed), f"at {tech_hours:g} h/day", RED)
            st.write("")
            kpi(st, "False alarms", f"{cur.false_alarms_per_day:.1f}/day",
                f"median lead {cur.median_lead_time_h:.0f} h", AMBER)


@st.cache_data
def cached_tradeoff(per_insp, min_risk):
    test = scores[(scores["timestamp"] >= VAL_END) & (scores["usable"] == 1)].reset_index(drop=True)
    return capacity_tradeoff(test, test["prob"].values, list(range(0, 25)), per_insp, min_risk)


def timeline():
    hero("Machine timeline", "Sensor history, maintenance resets, failures and predicted risk for one machine.")
    maint, fails = load_events()
    lo, hi = scores["timestamp"].min().date(), scores["timestamp"].max().date()
    with st.container(key="card_tl"):
        c1, c2, c3 = st.columns([1, 2.2, 2], vertical_alignment="bottom")
        mid = c1.selectbox("Machine", sorted(scores["machineID"].unique()))
        preset = c2.segmented_control("Period", ["Test period", "Last 30 days", "Full year", "Custom"],
                                      default="Test period")
        if preset == "Custom":
            rng = c3.date_input("From – to", (VAL_END.date(), hi), min_value=lo, max_value=hi)
            t0, t1 = (rng if isinstance(rng, tuple) and len(rng) == 2 else (VAL_END.date(), hi))
        else:
            t0 = {"Test period": VAL_END.date(), "Last 30 days": (pd.Timestamp(hi) - pd.Timedelta(days=30)).date(), "Full year": lo}.get(
                preset, VAL_END.date())
            t1 = hi
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1) + pd.Timedelta(days=1)

    info = bundle["machines"].set_index("machineID").loc[mid]
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Model", info["model"], f"{info['age']} years old", SLATE)
    kpi(k2, "Failures in 2015", int((fails["machineID"] == mid).sum()), "all components", RED)
    kpi(k3, "Maintenance events", int((maint["machineID"] == mid).sum()), "since mid-2014", GREEN)
    held = mid in cfg["holdout_machines"]
    kpi(k4, "Population", "Withheld" if held else "Training", "never seen by the model" if held else
        "used for training before Sep 2015", AMBER if held else BLUE)

    hv = load_vibration(mid)
    hv = hv[hv["datetime"].between(t0, t1)]
    sc = scores[(scores["machineID"] == mid) & scores["timestamp"].between(t0, t1)]
    mm = maint[(maint["machineID"] == mid) & maint["datetime"].between(t0, t1)]
    ff = fails[(fails["machineID"] == mid) & fails["datetime"].between(t0, t1)]

    with st.container(key="card_tlchart"):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.52, 0.48], vertical_spacing=0.09,
                            subplot_titles=("Vibration · hourly and reset-aware 24 h mean",
                                            f"Predicted risk of a fault within {H} h"))
        fig.add_scatter(x=hv["datetime"], y=hv["vibration"], line=dict(color="#CBD5E1", width=1),
                        name="Hourly vibration", row=1, col=1)
        fig.add_scatter(x=hv["datetime"], y=hv["vibration_mean_24h"], line=dict(color=BLUE, width=2.5),
                        name="24 h mean (restarts at maintenance)", row=1, col=1)
        fig.add_scatter(x=sc["timestamp"], y=sc["prob_high"], line=dict(width=0), showlegend=False, row=2, col=1,
                        hoverinfo="skip")
        fig.add_scatter(x=sc["timestamp"], y=sc["prob_low"], fill="tonexty", line=dict(width=0),
                        fillcolor="rgba(217,119,6,0.18)", name="Ensemble range", row=2, col=1, hoverinfo="skip")
        fig.add_scatter(x=sc["timestamp"], y=sc["prob"], line=dict(color=AMBER, width=2.5), name="Risk",
                        row=2, col=1, hovertemplate="%{x|%d %b}: %{y:.0%}<extra></extra>")
        fig.add_scatter(x=sc["timestamp"], y=sc["baseline_prob"], line=dict(color=SLATE, dash="dot"),
                        name="Usage-age baseline", row=2, col=1)
        fig.add_hline(y=THRESH, line_dash="dash", line_color=RED, row=2, col=1,
                      annotation_text="alert threshold", annotation_font_color=RED)
        for d in mm["datetime"].unique():
            fig.add_vline(x=d, line_color=GREEN, line_dash="dot", opacity=0.55)
        for r in ff.itertuples():
            fig.add_vline(x=r.datetime, line_color=RED, line_width=2)
            fig.add_annotation(x=r.datetime, y=1.04, yref="paper", text=f"✖ {r.failure}", showarrow=False,
                               font=dict(color=RED, size=11))
        if t0 < VAL_END:
            fig.add_vrect(x0=t0, x1=min(VAL_END, t1), fillcolor=SLATE, opacity=0.07, line_width=0, row=2, col=1,
                          annotation_text="in-sample", annotation_position="top left")
        style_fig(fig, 620).update_layout(legend=dict(y=-0.08, yanchor="top", x=0, xanchor="left"))
        fig.update_yaxes(range=[0, 1], tickformat=".0%", row=2, col=1)
        st.plotly_chart(fig, config={"displayModeBar": False})
        st.html(f'<div class="small">{badge("┆ maintenance (reset)", "b-low")}{badge("│ failure", "b-high")}'
                f'Scores before {VAL_END:%d %b %Y} are in-sample and look better than reality.</div>')

    notes = applicability(bundle, sc.iloc[-1].to_dict() | {"machineID": mid}) if len(sc) else []
    for n in notes:
        st.warning(n, icon="⚠️")
    ev = pd.concat([mm.assign(Event="Maintenance · " + mm["comp"]), ff.assign(Event="FAILURE · " + ff["failure"])])
    if len(ev):
        with st.expander(f"Event log ({len(ev)} events in this period)"):
            st.dataframe(ev.sort_values("datetime")[["datetime", "Event"]].rename(columns={"datetime": "Time"}),
                         hide_index=True, width="stretch")


def new_machine():
    hero("New machine check", "Score a sensor trace the model has never seen, with honest limits on how far to trust it.")
    samples = sorted(p.name for p in (ROOT / "data" / "samples").glob("machine*_trace.csv"))
    names = {s: f"Sample: machine {s.split('_')[0][7:]}" for s in samples}
    with st.container(key="card_src"):
        src = st.segmented_control("Trace source", ["Upload CSV"] + samples, default=samples[0] if samples else
                                   "Upload CSV", format_func=lambda s: names.get(s, "⬆ Upload CSV"))
        src = src or "Upload CSV"
        sample_id = int(src.split("_")[0][7:]) if src != "Upload CSV" else None
        if src == "Upload CSV":
            u1, u2, u3 = st.columns(3)
            up = u1.file_uploader("Telemetry CSV (required)", type="csv",
                                  help="Columns: datetime, volt, rotate, pressure, vibration (hourly, ≥ 24 rows)")
            up_m = u2.file_uploader("Maintenance log (optional)", type="csv", help="Columns: datetime, comp")
            up_e = u3.file_uploader("Error log (optional)", type="csv", help="Columns: datetime, errorID")
        else:
            st.caption(f"Real 21-day trace plus the maintenance and error logs of machine {sample_id}, "
                       "which was withheld from training.")
            up = ROOT / "data" / "samples" / src
            up_m, up_e = [ROOT / "data" / "samples" / src.replace("trace", x) for x in ("maint", "errors")]
        reg = bundle["machines"].set_index("machineID")
        models = ["model1", "model2", "model3", "model4", "unknown"]
        c1, c2 = st.columns(2)
        mtype = c1.selectbox("Machine model", models,
                             index=models.index(reg.loc[sample_id, "model"]) if sample_id else 4, key=f"mt{src}")
        age = c2.number_input("Machine age (years)", 0, 40, int(reg.loc[sample_id, "age"]) if sample_id else 5,
                              key=f"ag{src}")

    def read_log(f, cols):
        if f is None:
            return pd.DataFrame(columns=["machineID"] + cols).astype({"datetime": "datetime64[ns]"}), False
        d = pd.read_csv(f)
        missing = [c for c in cols if c not in d.columns]
        if missing:
            raise ValueError(f"log is missing column(s) {missing}")
        d = d[cols].assign(machineID=-1)
        d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
        return d.dropna(subset=["datetime"]), True

    try:
        raw_df = pd.read_csv(up) if up is not None else None
        maint, _ = read_log(up_m, ["datetime", "comp"])
        errs, has_errs = read_log(up_e, ["datetime", "errorID"])
    except Exception as e:  # noqa: BLE001 - show any parsing problem to the user
        st.error(f"Could not read the file: {e}")
        return
    if raw_df is None:
        st.info("Upload a telemetry CSV, or pick one of the sample traces above.")
        return
    problems = [c for c in ["datetime"] + SENSOR_COLS if c not in raw_df.columns]
    if problems:
        st.error(f"Missing required columns: {', '.join(problems)}")
        return

    df = raw_df[["datetime"] + SENSOR_COLS].copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    for c in SENSOR_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = int(df["datetime"].isna().sum())
    df = df.dropna(subset=["datetime"])
    df["datetime"] = df["datetime"].dt.floor("h")
    df = df.drop_duplicates("datetime").sort_values("datetime").set_index("datetime").asfreq("h").reset_index()
    gaps = int(df[SENSOR_COLS].isna().any(axis=1).sum())
    if len(df) < 24:
        st.error("Need at least 24 hourly readings to score a machine.")
        return
    if bad:
        st.warning(f"Dropped {bad} rows with an unreadable timestamp.")
    df["machineID"] = -1
    end = df["datetime"].max()
    maint = maint[maint["datetime"] <= end].astype({"machineID": "int64"})  # nothing after the prediction time
    errs = errs[errs["datetime"] <= end].astype({"machineID": "int64"})
    machines = pd.DataFrame([{"machineID": -1, "model": mtype, "age": age}])
    snap = build_snapshots(hourly_features(df, errs, maint), machines, last_only=True)
    res = predict_with_uncertainty(bundle, snap).iloc[0]
    row = snap.iloc[0]
    notes = applicability(bundle, row.to_dict())
    if not has_errs:
        notes.append("No error log supplied: error counts assumed zero.")
    if gaps:
        notes.append(f"{gaps} hourly readings are missing (sensor gaps); windows use the readings available.")

    lvl, cls, color = level(res.prob)
    section(f"Prediction for {row['timestamp']:%d %b %Y, %H:%M}")
    g, info = st.columns([1.1, 1.6], gap="large")
    with g, st.container(key="card_gauge"):
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=res.prob * 100, number=dict(suffix="%", valueformat=".0f", font=dict(size=46, color=color)),
            title=dict(text=f"Risk of a fault within {H} h", font=dict(size=14)),
            gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=color, thickness=0.28),
                       steps=[dict(range=[0, THRESH * 100], color="#DCFCE7"),
                              dict(range=[THRESH * 100, 60], color="#FEF3C7"), dict(range=[60, 100], color="#FEE2E2")],
                       threshold=dict(line=dict(color="#0F172A", width=3), value=THRESH * 100))))
        style_fig(fig, 260).update_layout(margin=dict(t=40, b=0))
        st.plotly_chart(fig, config={"displayModeBar": False})
        st.html(f'<div style="text-align:center">{badge(lvl + " risk", cls)}'
                f'{badge(f"range {res.prob_low:.0%}–{res.prob_high:.0%}", "b-muted")}</div>')
    with info:
        rec = res.prob >= THRESH
        with st.container(key="card_rec"):
            st.html(f'<div class="l small" style="text-transform:uppercase;letter-spacing:.06em">Recommendation</div>'
                    f'<div class="mname" style="font-size:1.4rem;color:{RED if rec else GREEN}">'
                    f'{"Schedule an inspection" if rec else "No inspection needed now"}</div>'
                    f'<div class="small">Alert threshold {THRESH:.0%} · horizon {H} h · '
                    f'{len(df)} hourly readings used</div>')
        if notes:
            st.warning("**Applicability limits**: treat this score as indicative, not certain.\n\n" +
                       "\n".join(f"- {n}" for n in notes), icon="⚠️")
        else:
            st.success("Inputs are within the range the model was validated on.", icon="✅")
    a, b = st.columns(2, gap="large")
    with a, st.container(key="card_factors"):
        st.plotly_chart(factor_chart(explain(bundle, snap).iloc[0]), config={"displayModeBar": False})
    with b, st.container(key="card_trace"):
        fig = make_subplots(rows=2, cols=2, shared_xaxes=True, subplot_titles=SENSOR_COLS, vertical_spacing=0.18)
        for i, col in enumerate(SENSOR_COLS):
            fig.add_scatter(x=df["datetime"], y=df[col], line=dict(width=1.2, color=[BLUE, AMBER, GREEN, RED][i]),
                            showlegend=False, row=i // 2 + 1, col=i % 2 + 1)
        style_fig(fig, 240)
        st.plotly_chart(fig, config={"displayModeBar": False})


def evaluation():
    hero("Model evaluation", "How well the models work on unseen dates and unseen machines.")
    s = scores[scores["usable"] == 1]
    cards = [("Target", f"At 06:00 each day: will a component fail within the next {H} h? "
                        "Features only use data from before the prediction time."),
             ("Maintenance resets", "Each maintenance starts a new segment; rolling sensor windows never cross it."),
             ("Censoring", f"Snapshots whose {H} h window runs past the data end, or within 24 h after a failure, "
                           "are excluded."),
             ("Splits", f"Train < {cfg['train_end']} · calibrate to {cfg['val_end']} · test after. "
                        f"Machines {', '.join(map(str, cfg['holdout_machines']))} never seen in training.")]
    cols = st.columns(4)
    for c, (t, body) in zip(cols, cards):
        c.html(f'<div class="kpi" style="--c:{BLUE}"><div class="l">{t}</div><div class="small" '
               f'style="margin-top:6px">{body}</div></div>')
    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    res = pd.read_csv(REPORTS / "results.csv")
    xg = res[(res["split"] == "test") & res["model"].str.startswith("XGBoost")].iloc[0]
    bl = res[(res["split"] == "test") & res["model"].str.startswith("Usage")].iloc[0]
    kpi(k1, "At-risk snapshots", f"{int(s['label'].sum()):,}", f"of {len(s):,} ({s['label'].mean():.1%})", SLATE)
    kpi(k2, "PR-AUC (test)", f"{xg.pr_auc:.2f}", f"baseline {bl.pr_auc:.2f}", BLUE)
    kpi(k3, "Failures caught", f"{xg.event_recall:.0%}", f"{int(xg.events_caught)} of {int(xg.events)} (threshold)",
        GREEN)
    kpi(k4, "False alarms", f"{xg.false_alarms_per_day:.1f}/day", f"baseline {bl.false_alarms_per_day:.1f}/day", AMBER)

    section("Baseline vs models", "PR-AUC is the headline metric because failures are rare (3.9 % of snapshots).")
    with st.container(key="card_eval"):
        a, b = st.columns([1, 1.5], gap="large")
        first = res.drop_duplicates(["split", "model"])
        fig = go.Figure()
        for split, color in (("test", BLUE), ("holdout_machines", AMBER)):
            d = first[first["split"] == split]
            fig.add_bar(x=d["model"].str.split().str[0].replace({"Usage-age": "Baseline", "Logistic": "LogReg"}), y=d["pr_auc"], name=split.replace("_", " "),
                        marker_color=color, text=d["pr_auc"].round(2), textposition="outside")
        style_fig(fig, 330).update_layout(yaxis=dict(range=[0, 1], title="PR-AUC"), barmode="group")
        a.plotly_chart(fig, config={"displayModeBar": False})
        show = res[["split", "model", "policy", "pr_auc", "event_recall", "median_lead_time_h",
                    "false_alarms_per_day"]].rename(columns={
            "split": "Split", "model": "Model", "policy": "Alert policy", "pr_auc": "PR-AUC",
            "event_recall": "Recall", "median_lead_time_h": "Lead (h)", "false_alarms_per_day": "False alarms/day"})
        b.dataframe(show, hide_index=True, width="stretch", height=330, column_config={
            "PR-AUC": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "Recall": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=1),
            "False alarms/day": st.column_config.NumberColumn(format="%.1f")})

    tabs = st.tabs(["Error examples", "Feature ledger", "EDA figures", "Experiment log"])
    with tabs[0]:
        st.dataframe(pd.read_csv(REPORTS / "error_examples.csv"), hide_index=True, width="stretch",
                     column_config={"prob": st.column_config.ProgressColumn("Risk", format="%.2f", min_value=0,
                                                                            max_value=1)})
    with tabs[1]:
        st.dataframe(pd.read_csv(REPORTS / "feature_ledger.csv"), hide_index=True, width="stretch")
    with tabs[2]:
        figs = sorted(REPORTS.glob("fig*.png"))
        if not figs:
            st.info("Run `python -m src.eda` to create the figures.")
        for c, f in zip(st.columns(len(figs) or 1), figs):
            c.image(str(f))
    with tabs[3]:
        st.dataframe(pd.read_csv(REPORTS / "experiment_log.csv"), hide_index=True, width="stretch")


def audit_page():
    hero("Audit log", "Every technician action and override, with the model version that produced the score.")
    log = read_audit()
    if log.empty:
        st.info("No actions logged yet. Use **Log action** or **Override** on the dashboard.")
        return
    c = st.columns(4)
    kpi(c[0], "Actions logged", len(log), f"{log['user'].nunique()} technician(s)", BLUE)
    kpi(c[1], "Overrides", int(log["action"].str.contains("override").sum()), "dismissed or forced", AMBER)
    kpi(c[2], "Faults found", int((log["action"] == "Inspected - fault found").sum()), "on inspection", RED)
    kpi(c[3], "No fault found", int((log["action"] == "Inspected - no fault found").sum()), "on inspection", GREEN)
    st.write("")
    with st.container(key="card_audit"):
        st.dataframe(log.sort_values("logged_at", ascending=False), hide_index=True, width="stretch",
                     column_config={"risk": st.column_config.ProgressColumn("Risk", format="%.2f", min_value=0,
                                                                            max_value=1)})
        st.download_button("Download audit log (CSV)", log.to_csv(index=False), "audit_log.csv", "text/csv",
                           icon=":material/download:")


nav = st.navigation([
    st.Page(dashboard, title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page(timeline, title="Machine timeline", icon=":material/timeline:", url_path="timeline"),
    st.Page(new_machine, title="New machine check", icon=":material/add_circle:", url_path="new-machine"),
    st.Page(evaluation, title="Model evaluation", icon=":material/analytics:", url_path="evaluation"),
    st.Page(audit_page, title="Audit log", icon=":material/fact_check:", url_path="audit"),
], position="top")
nav.run()
