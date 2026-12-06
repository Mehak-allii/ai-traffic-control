"""
AI Adaptive Traffic Signal Control – Streamlit dashboard.

    streamlit run app.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import config as C
from controllers.baselines import FixedTime, LongestQueue, MaxPressure
from env.geometry import approach_names, network_geometry
from env.traffic_env import TrafficEnv

st.set_page_config(page_title="AI Traffic Signal Control", page_icon="🚦", layout="wide")

# --------------------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: Inter, 'Segoe UI', sans-serif; }
.stApp { background: linear-gradient(180deg, #e0f2fe 0%, #f1f5f9 260px, #f8fafc 100%) fixed; color:#0f172a; }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e2e8f0; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; max-width: 1500px; }
.hero { display:flex; align-items:center; justify-content:space-between; gap:20px; margin-bottom: 8px; }
.hero h1 { font-size: 34px; font-weight: 800; margin: 0; letter-spacing: -.5px;
           background: linear-gradient(90deg,#0f172a 0%,#0369a1 55%,#15803d 100%); -webkit-background-clip:text; color: transparent; }
.hero p { color:#475569; margin: 4px 0 0 0; font-size: 15px; }
.lights { display:flex; gap:10px; padding:10px 14px; background:#1f2937; border-radius:16px; border:2px solid #facc15;
          box-shadow:0 6px 18px rgba(15,23,42,.18); }
.lights span { width:18px; height:18px; border-radius:50%; display:block; }
.l-r { background:#ef4444; box-shadow:0 0 14px #ef4444; animation: blink 3s infinite; }
.l-y { background:#f59e0b; box-shadow:0 0 14px #f59e0b; animation: blink 3s 1s infinite; }
.l-g { background:#22c55e; box-shadow:0 0 14px #22c55e; animation: blink 3s 2s infinite; }
@keyframes blink { 0%,30% {opacity:1} 34%,100% {opacity:.18; box-shadow:none} }
.chips { display:flex; gap:8px; flex-wrap:wrap; margin: 10px 0 18px 0; }
.chip { font-size:12px; font-weight:600; padding:5px 11px; border-radius:999px; background:#ffffff;
        border:1px solid #e2e8f0; color:#334155; box-shadow:0 1px 2px rgba(15,23,42,.05); }
.chip.ok { color:#15803d; border-color:#bbf7d0; background:#f0fdf4; }
.chip.warn { color:#b45309; border-color:#fde68a; background:#fffbeb; }
.kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin: 16px 0 6px 0; }
.kpi { background:#ffffff; border:1px solid #e2e8f0; border-radius:16px; padding: 14px 16px; position:relative; overflow:hidden;
       box-shadow:0 4px 14px rgba(15,23,42,.06); }
.kpi:before { content:''; position:absolute; left:0; top:0; bottom:0; width:4px; background: var(--acc, #0284c7); }
.kpi .lab { font-size:11px; font-weight:700; letter-spacing:1.1px; color:#64748b; text-transform:uppercase; }
.kpi .val { font: 700 27px 'JetBrains Mono', monospace; color:#0f172a; margin-top:6px; }
.kpi .val small { font-size: 14px; color:#64748b; margin-left:3px; }
.kpi .note { font-size:12px; color:#64748b; margin-top:2px; }
.sec { font-size:13px; font-weight:700; letter-spacing:1.6px; color:#64748b; text-transform:uppercase; margin: 22px 0 8px 0; }
.card { background:#ffffff; border:1px solid #e2e8f0; border-radius:16px; padding: 16px 18px; box-shadow:0 4px 14px rgba(15,23,42,.05); }
.card h4 { margin: 0 0 6px 0; color:#0f172a; }
.card p, .card li { color:#334155; font-size: 14px; line-height: 1.55; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background:#ffffff; border-radius: 12px 12px 0 0; padding: 10px 18px; font-weight:600; border:1px solid #e2e8f0; }
.stTabs [aria-selected="true"] { background:#0284c7 !important; color:#ffffff !important; }
div.stButton > button { border-radius: 12px; font-weight: 700; border:none;
       background: linear-gradient(90deg, #0284c7, #16a34a); color:#ffffff; padding: .6rem 1rem; box-shadow:0 4px 12px rgba(2,132,199,.25); }
div.stButton > button:hover { filter: brightness(1.08); color:#ffffff; }
[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; }
.empty { text-align:center; padding: 80px 20px; border:2px dashed #cbd5e1; border-radius:18px; color:#64748b; background:#ffffff; }
.empty b { color:#0f172a; font-size:18px; }
.layouts { display:grid; grid-template-columns: repeat(6, 1fr); gap:10px; margin: 6px 0 16px 0; }
.lay { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:10px 12px; font-size:12px; color:#475569; }
.lay b { display:block; color:#0f172a; font-size:13px; }
.lay.on { border:2px solid #0284c7; background:#f0f9ff; }
</style>
""", unsafe_allow_html=True)

PLOT = dict(template="plotly_white", paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,.75)",
            font=dict(family="Inter, sans-serif", color="#334155"), margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", y=-0.18, x=0, yanchor="top"))
METRIC_NAMES = {"avg_wait_s": "Avg wait per vehicle (s)", "p95_wait_s": "95th-percentile wait (s)",
                "max_wait_s": "Longest single wait (s)", "avg_travel_time_s": "Avg travel time (s)",
                "amb_avg_stopped_s": "Ambulance stopped time (s)", "vehicles_served": "Vehicles served",
                "ped_avg_wait_s": "Pedestrian avg wait (s)", "peds_served": "Pedestrians crossed"}
DEMAND_NAMES = {"low": "Low", "normal": "Normal", "high": "Rush hour", "surge": "Sudden surge"}
PALETTE = ["#0284c7", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#db2777"]
CTRL_COLORS = {"DQN (AI)": "#16a34a", "Max-Pressure": "#0284c7", "Longest-Queue": "#7c3aed", "Fixed-Time": "#f59e0b",
               "Fixed-Time (no guard)": "#dc2626", "Longest-Queue (no guard)": "#db2777"}


def model_path(scenario):
    return C.MODEL_DIR / f"dqn_{scenario}.pt"


@st.cache_resource
def load_dqn(scenario, mtime):
    from controllers.dqn_agent import DQNAgent
    return DQNAgent.load(model_path(scenario))


def make_controller(name, scenario):
    if name == "DQN (AI)":
        p = model_path(scenario)
        if not p.exists():
            return None
        return load_dqn(scenario, p.stat().st_mtime)
    return {"Max-Pressure": MaxPressure, "Fixed-Time": FixedTime, "Longest-Queue": LongestQueue}[name]()


class QRecorder:
    """Wraps the DQN so the dashboard can show its Q-values at every decision."""
    def __init__(self, agent):
        self.agent, self.name, self.q = agent, agent.name, []

    def reset(self, env):
        self.q = []

    def act(self, env, obs):
        q = self.agent.q_values(obs)
        self.q.append([env.t - env.begin] + q.tolist())
        return self.agent.to_phase(env, int(np.argmax(q)))


@st.cache_resource
def _sim_store():
    return {}


def run_sim(scenario, demand, seed, ctrl_name, duration, amb_every, amb_on, fair_on, record=True, _progress=None,
            prot=C.PROTECTED_TURNS_ONLY):
    """Same settings a second time load instantly from memory instead of re-simulating."""
    key = (scenario, demand, seed, ctrl_name, duration, amb_every, amb_on, fair_on, record, prot)
    store = _sim_store()
    if key not in store:
        if len(store) > 24:
            store.pop(next(iter(store)))
        store[key] = _run_sim(scenario, demand, seed, ctrl_name, duration, amb_every, amb_on, fair_on, record, _progress, prot)
    return store[key]


def _run_sim(scenario, demand, seed, ctrl_name, duration, amb_every, amb_on, fair_on, record, progress, prot):
    ctrl = make_controller(ctrl_name, scenario)
    if ctrl is None:
        return None
    rec = QRecorder(ctrl) if ctrl_name == "DQN (AI)" else None
    env = TrafficEnv(scenario, demand, seed, fairness=fair_on, ambulance_priority=amb_on, duration_s=duration,
                     record_frames=record, log_steps=True, demo_ambulance_every_s=amb_every,
                     warmup_s=120 if record else 0, protected_turns=prot)
    summary = env.run(rec or ctrl, progress=progress)
    reasons = pd.Series([d.reason if d.applied != d.requested or d.reason == "ambulance" else "controller"
                         for d in env.decisions]).value_counts().to_dict()
    return {
        "summary": summary, "frames": env.frames if record else None, "events": env.events,
        "log": pd.DataFrame(env.step_log), "reasons": reasons, "n_phases": env.n_phases,
        "approaches": env.approaches, "q": rec.q if rec else None, "controller": ctrl_name,
        "q_labels": (["Keep green", "Switch"] if getattr(ctrl, "mode", "phase") == "keep_switch"
                     else [f"Phase {i + 1}" for i in range(env.n_phases)]),
        "scenario": scenario, "begin": env.begin, "settings": dict(demand=demand, seed=seed, duration=duration,
                                                                    amb=amb_on, fair=fair_on),
    }


def kpi(label, value, unit="", note="", acc="#0284c7"):
    return f'<div class="kpi" style="--acc:{acc}"><div class="lab">{label}</div><div class="val">{value}<small>{unit}</small></div><div class="note">{note}</div></div>'


def fmt_clock(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}"


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🚦 Simulation setup")
    scenario = st.selectbox("Junction layout", list(C.SCENARIOS),
                            format_func=lambda s: f"{C.SCENARIOS[s]['label']}")
    demand = st.select_slider("Traffic level", options=list(C.DEMAND_LEVELS), value="high",
                              format_func=lambda d: {"low": "Low", "normal": "Normal", "high": "Rush hour", "surge": "Sudden surge"}[d])
    seed = st.slider("Test day (random seed)", min(C.SEEDS["test"]), max(C.SEEDS["test"]), C.SEEDS["test"][0],
                     help="Test days 16–25 were never used in training.")
    ctrl_name = st.radio("Signal controller", ["DQN (AI)", "Max-Pressure", "Longest-Queue", "Fixed-Time"],
                         help="DQN is our trained reinforcement-learning agent. The others are baselines.")
    duration = st.select_slider("Simulated time", options=[300, 600, 900, 1200], value=600,
                                format_func=lambda s: f"{s // 60} min")
    st.markdown("### 🛡️ Safety rules")
    amb_on = st.toggle("🚑 Ambulance priority", value=True, help=f"Ambulances within {C.EMERGENCY_DETECT_M} m get a green.")
    fair_on = st.toggle("⚖️ Fairness guard (no side waits too long)", value=True,
                        help=f"If any approach waits ≥ {C.MAX_WAIT_S} s it is served next, even if the other side is busier.")
    prot_on = False   # strict protected-left mode is kept in the code (config.PROTECTED_TURNS_ONLY) but not offered
    amb_every = st.select_slider("Ambulances in demo", options=[0, 240, 120], value=120,
                                 format_func=lambda s: {0: "Random (≈4/h)", 240: "Every 4 min", 120: "Every 2 min"}[s])
    run = st.button("▶  Run simulation", width="stretch")
    st.caption(f"Signal rules: min green {C.MIN_GREEN_S}s · max green {C.MAX_GREEN_S}s · yellow {C.YELLOW_S}s · "
               f"all-red {C.ALL_RED_S}–{C.ALL_RED_MAX_S}s (held until the junction and crossings are clear) · "
               f"pedestrians wait at most ≈{C.MAX_PED_WAIT_S}s")

# --------------------------------------------------------------------------- header
has_model = model_path(scenario).exists()
st.markdown(f"""
<div class="hero"><div><h1>AI Adaptive Traffic Signal Control</h1>
<p>A deep reinforcement-learning agent times the lights for cars, buses, bikes, ambulances and people on foot —
with safe clearance, ambulance priority and fairness rules so no road and no pedestrian is left waiting.</p></div>
<div class="lights"><span class="l-r"></span><span class="l-y"></span><span class="l-g"></span></div></div>
<div class="chips"><span class="chip ok">● SUMO simulator connected</span>
<span class="chip {'ok' if has_model else 'warn'}">{'● DQN model loaded' if has_model else '● DQN not trained yet'}</span>
<span class="chip">{C.SCENARIOS[scenario]['label']}</span>
<span class="chip">Cars · Bikes · Trucks · Buses · Vans · Ambulances · Pedestrians</span></div>
<div class="layouts">{"".join(f'<div class="lay {"on" if k == scenario else ""}"><b>{v["kind"].upper()}</b>{v["label"]}</div>' for k, v in C.SCENARIOS.items())}</div>
""", unsafe_allow_html=True)

if run:
    if ctrl_name == "DQN (AI)" and not has_model:
        st.error("The DQN model for this intersection has not been trained yet. Run `python -m training.train_dqn` first.")
    else:
        bar = st.progress(0.0, text="Running SUMO simulation…")
        t0 = time.time()
        try:
            res = run_sim(scenario, demand, seed, ctrl_name, duration, amb_every or None, amb_on, fair_on,
                          _progress=lambda p: bar.progress(p, text=f"Simulating… {int(p * 100)}%"), prot=prot_on)
            st.session_state["res"] = dict(res, runtime=time.time() - t0)
        except Exception as e:  # SUMO missing / crashed: show a clear message instead of a stack trace
            st.error(f"The simulation could not run: {e}. Check that SUMO is installed (pip install eclipse-sumo).")
        bar.empty()

tab_live, tab_cmp, tab_ai, tab_pred, tab_classic, tab_data = st.tabs(
    ["🚦 Live Intersection", "📊 Compare Controllers", "🧠 AI Model", "📈 Queue Prediction", "🧩 Classic AI",
     "📚 Dataset & Method"])

# =========================================================================== LIVE
with tab_live:
    res = st.session_state.get("res")
    if not res:
        st.markdown('<div class="empty"><b>Choose your settings and press “Run simulation”.</b><br><br>'
                    'You will see the intersection come alive: cars, bikes, trucks, buses and ambulances, '
                    'with the AI controlling the signals in real time.</div>', unsafe_allow_html=True)
    else:
        names = approach_names(res["scenario"])
        sim_json = json.dumps({"frames": res["frames"], "events": res["events"], "controller": res["controller"],
                               "scenario_label": C.SCENARIOS[res["scenario"]]["label"], "begin": res["begin"],
                               "n_phases": res["n_phases"], "is_ai": res["controller"] == "DQN (AI)"},
                              separators=(",", ":"))
        html = (Path(__file__).parent / "app" / "sim_view.html").read_text(encoding="utf-8")
        html = html.replace("__GEO__", network_geometry(res["scenario"])).replace("__SIM__", sim_json).replace("__HEIGHT__", "680")
        components.html(html, height=690)

        s = res["summary"]
        amb_n = sum(1 for e in res["events"] if e["type"] == "ambulance")
        fair_n = sum(1 for e in res["events"] if e["type"] in ("fairness", "unblock"))
        st.markdown('<div class="kpis">' +
                    kpi("Avg wait / vehicle", f"{s['avg_wait_s']:.1f}", "s", "time stopped at the signal", "#0284c7") +
                    kpi("95% of vehicles wait <", f"{s['p95_wait_s']:.0f}", "s", "worst-case for most drivers", "#7c3aed") +
                    kpi("Longest single wait", f"{s['max_wait_s']:.0f}", "s", f"fairness limit {C.MAX_WAIT_S}s", "#f59e0b") +
                    kpi("Vehicles served", f"{s['vehicles_served']}", "", "completed their trip", "#16a34a") +
                    kpi("Ambulance stopped", f"{s['amb_avg_stopped_s']:.1f}", "s", f"{amb_n} priority actions", "#dc2626") +
                    kpi("Fairness / unblock", f"{fair_n}", "", "times a waiting or blocked side was served", "#f59e0b") +
                    kpi("Pedestrians crossed", f"{s.get('peds_served', 0)}", "", "people who finished their walk", "#16a34a") +
                    kpi("Pedestrian avg wait", f"{s.get('ped_avg_wait_s', 0):.1f}", "s", "time waiting at the kerb", "#db2777") +
                    '</div>', unsafe_allow_html=True)

        log = res["log"]
        c1, c2 = st.columns([2.2, 1])
        with c1:
            fig = go.Figure()
            for i, ap in enumerate(res["approaches"]):
                fig.add_scatter(x=log["t"] / 60, y=log[f"{ap}|halted"], name=names[ap], mode="lines",
                                line=dict(width=2.4, color=PALETTE[i % 6], shape="spline"))
            for e in res["events"]:
                if e["type"] == "ambulance":
                    fig.add_vline(x=e["t"] / 60, line=dict(color="#dc2626", width=1, dash="dot"))
            fig.update_layout(**PLOT, title="Queue (stopped vehicles) on each approach", height=330,
                              xaxis_title="minutes", yaxis_title="vehicles")
            st.plotly_chart(fig, width="stretch")
        with c2:
            lab = {"pedestrian": "Pedestrian walk", "controller": "Controller decision", "min-green": "Min-green hold", "max-green": "Max-green switch",
                   "fairness": "Fairness override", "ambulance": "Ambulance priority", "unblock": "Unblock (turn arrow)",
                   "queue-clear": "Holding green to clear queue"}
            col = {"pedestrian": "#db2777", "controller": "#0284c7", "min-green": "#475569", "max-green": "#7c3aed", "fairness": "#f59e0b",
                   "ambulance": "#dc2626", "unblock": "#16a34a", "queue-clear": "#0ea5e9"}
            r = res["reasons"]
            fig = go.Figure(go.Pie(labels=[lab.get(k, k) for k in r], values=list(r.values()), hole=.62,
                                   marker=dict(colors=[col.get(k, "#94a3b8") for k in r], line=dict(color="#ffffff", width=3)),
                                   textinfo="percent", textposition="inside", insidetextorientation="horizontal"))
            fig.update_layout(**PLOT, title="Who decided each 5-second step?", height=330, showlegend=True)
            fig.update_layout(legend=dict(orientation="v", y=.5, x=1.02, yanchor="middle"))
            st.plotly_chart(fig, width="stretch")

        fig = go.Figure()
        for i, ap in enumerate(res["approaches"]):
            fig.add_scatter(x=log["t"] / 60, y=log[f"{ap}|max_wait"], name=names[ap], mode="lines",
                            line=dict(width=2, color=PALETTE[i % 6]))
        fig.add_hline(y=C.MAX_WAIT_S, line=dict(color="#f59e0b", dash="dash"), annotation_text=f"fairness limit {C.MAX_WAIT_S}s",
                      annotation_font_color="#f59e0b")
        fig.update_layout(**PLOT, title="Longest wait on each approach — the fairness guard steps in when a line reaches the limit",
                          height=300, xaxis_title="minutes", yaxis_title="seconds")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Average all-red clearance {s['avg_all_red_s']:.1f}s per switch · Simulation took {res['runtime']:.1f}s · {res['settings']['demand']} traffic · test day {res['settings']['seed']}")

# =========================================================================== COMPARE
with tab_cmp:
    st.markdown('<div class="sec">Quick head-to-head (same traffic, same day)</div>', unsafe_allow_html=True)
    cc1, cc2 = st.columns([1, 3])
    with cc1:
        cmp_dur = st.select_slider("Length", options=[600, 1800, 3600], value=600, format_func=lambda s: f"{s // 60} min", key="cmpdur")
        go_cmp = st.button("⚔️  Compare all controllers", width="stretch")
    if go_cmp:
        rows = []
        bar = st.progress(0.0, text="Running controllers…")
        names_c = (["DQN (AI)"] if has_model else []) + ["Max-Pressure", "Longest-Queue", "Fixed-Time"]
        for i, n in enumerate(names_c):
            bar.progress(i / len(names_c), text=f"Running {n}…")
            try:
                r = run_sim(scenario, demand, seed, n, cmp_dur, amb_every or None, amb_on, fair_on, record=False, prot=prot_on)
                rows.append({"controller": n, **r["summary"]})
            except Exception as e:
                st.error(f"{n} could not run: {e}")
        bar.empty()
        if rows:
            st.session_state["cmp"] = pd.DataFrame(rows)
    cmp = st.session_state.get("cmp")
    if cmp is not None:
        mets = [("avg_wait_s", "Avg wait (s)"), ("p95_wait_s", "95th pct wait (s)"), ("max_wait_s", "Longest wait (s)"),
                ("avg_travel_time_s", "Avg travel time (s)"), ("amb_avg_stopped_s", "Ambulance stopped (s)"), ("vehicles_served", "Vehicles served")]
        cols = st.columns(3)
        for i, (m, t) in enumerate(mets):
            fig = go.Figure(go.Bar(x=cmp["controller"], y=cmp[m], marker_color=[CTRL_COLORS.get(c, "#0284c7") for c in cmp["controller"]],
                                   text=cmp[m].round(1), textposition="outside"))
            fig.update_layout(**PLOT, title=t, height=280, showlegend=False)
            cols[i % 3].plotly_chart(fig, width="stretch")

    st.markdown('<div class="sec">Benchmark on unseen test days (mean over seeds)</div>', unsafe_allow_html=True)
    ev_path = C.RESULTS_DIR / f"eval_{scenario}.csv"
    if ev_path.exists():
        ev = pd.read_csv(ev_path)
        metric = st.selectbox("Metric", ["avg_wait_s", "p95_wait_s", "max_wait_s", "avg_travel_time_s", "amb_avg_stopped_s",
                                         "vehicles_served", "ped_avg_wait_s", "peds_served"],
                              format_func=lambda m: METRIC_NAMES[m])
        agg = ev.groupby(["controller", "demand"])[metric].agg(["mean", "std"]).reset_index()
        fig = go.Figure()
        for c in agg["controller"].unique():
            d = agg[agg.controller == c].set_index("demand").reindex(list(C.DEMAND_LEVELS)).reset_index()
            fig.add_bar(x=[DEMAND_NAMES[x] for x in d["demand"]], y=d["mean"], name=c, marker_color=CTRL_COLORS.get(c, "#94a3b8"),
                        error_y=dict(type="data", array=d["std"], color="rgba(255,255,255,.35)"))
        fig.update_layout(**PLOT, barmode="group", height=380, title=f"{METRIC_NAMES[metric]} by traffic level (error bar = std over test days)")
        st.plotly_chart(fig, width="stretch")
        tbl = ev.groupby("controller")[[c for c in ["avg_wait_s", "p95_wait_s", "max_wait_s", "avg_travel_time_s", "amb_avg_stopped_s",
                                                    "vehicles_served", "ped_avg_wait_s", "peds_served"] if c in ev]].mean().round(1)
        st.dataframe(tbl.sort_values("avg_wait_s").rename(columns=METRIC_NAMES), width="stretch")
        st.caption(f"{ev['seed'].nunique()} test days × {ev['demand'].nunique()} traffic levels per controller. "
                   "‘no guard’ = the controller without the fairness and ambulance rules.")
    else:
        st.info("Run `python -m training.evaluate` to produce the full benchmark table.")

# =========================================================================== AI MODEL
with tab_ai:
    a1, a2 = st.columns([1.1, 1])
    with a1:
        st.markdown(f"""<div class="card"><h4>How the AI agent works</h4>
<p><b>Algorithm: Dueling Double Deep Q-Network with 3-step returns, learning from demonstrations</b> (one agent trained
per junction). Every {C.DECISION_INTERVAL_S} seconds it looks at the junction and decides whether to <b>keep</b> the current
green or <b>switch</b> now; on a switch the phase with the most waiting traffic and pedestrians goes next.</p>
<ul><li><b>State ({TrafficEnv(scenario).n_state} numbers):</b> for each incoming lane ({C.DETECTION_M} m detection zone) — vehicles,
stopped vehicles, mean speed and longest wait; queues further back on each road; for every phase its pressure, oldest
wait and waiting pedestrians; people waiting at each crossing; current phase, time in green, queue-clearing time left
and approaching ambulances.</li>
<li><b>Reward:</b> −(stopped vehicles + waiting pedestrians + penalty for anyone waiting over {C.REWARD_WAIT_FREE_S}s
+ switch cost (a switch wastes ~5 s) + ambulance-stopped penalty).</li>
<li><b>Training in 3 stages:</b> (1) the agent watches {C.DQN['demo_episodes']} days run by Max-Pressure, the best
rule-based controller; (2) it learns to copy it ({C.DQN['pretrain_steps']:,} gradient steps, large-margin loss); (3) it then
controls the signal itself for {C.DQN['episodes']}+ simulated days (low/normal/rush/surge, extra ambulances) and learns to
beat its teacher. The checkpoint with the best score on separate validation days is kept.</li>
<li><b>Why these upgrades:</b> the dueling network learns how good a situation is separately from which action is best;
Double DQN stops Q-values being over-estimated; 3-step returns credit a switch for the queue it clears 10–15 s later;
demonstrations give the agent a strong starting policy, so it never has to learn from random behaviour.</li>
<li><b>Safety layer:</b> every action passes the Signal Guard — yellow, then all-red held until the junction and
crossings are clear, min/max green, ambulance priority, the {C.MAX_WAIT_S}s vehicle and ≈{C.MAX_PED_WAIT_S}s pedestrian
fairness limits, queue-clearing greens and unblock arrows. The AI can never create conflicting greens.</li></ul></div>""",
                    unsafe_allow_html=True)
    with a2:
        hp = pd.DataFrame({"value": [str(v) for v in C.DQN.values()]}, index=list(C.DQN.keys()))
        st.markdown('<div class="sec" style="margin-top:0">Hyper-parameters</div>', unsafe_allow_html=True)
        st.dataframe(hp, width="stretch", height=420)

    tr_path = C.RESULTS_DIR / f"training_{scenario}.csv"
    if tr_path.exists():
        tr_all = pd.read_csv(tr_path)
        tr = tr_all.dropna(subset=["reward"]) if "reward" in tr_all else tr_all
        b1, b2 = st.columns(2)
        fig = go.Figure()
        fig.add_scatter(x=tr.episode, y=tr.reward, mode="lines", name="episode reward", line=dict(color="rgba(2,132,199,.3)"))
        fig.add_scatter(x=tr.episode, y=tr.reward.rolling(10, min_periods=1).mean(), mode="lines", name="10-episode average",
                        line=dict(color="#0284c7", width=3))
        fig.update_layout(**PLOT, title="Training reward (higher is better; episode 0 = after imitation)", height=320,
                          xaxis_title="episode")
        b1.plotly_chart(fig, width="stretch")
        fig = go.Figure()
        fig.add_scatter(x=tr.episode, y=tr.avg_wait_s.rolling(10, min_periods=1).mean(), mode="lines", name="train avg wait (10-ep avg)",
                        line=dict(color="#7c3aed", width=2.5))
        vcol = "val_score" if "val_score" in tr_all else "val_avg_wait_s"
        if vcol in tr_all:
            v = tr_all.dropna(subset=[vcol])
            fig.add_scatter(x=v.episode, y=v[vcol], mode="lines+markers", name="validation score (lower = better)",
                            line=dict(color="#16a34a", width=3), marker=dict(size=8))
        fig.update_layout(**PLOT, title="Average wait while learning (lower is better)", height=320, xaxis_title="episode", yaxis_title="s")
        b2.plotly_chart(fig, width="stretch")

    res = st.session_state.get("res")
    if res and res.get("q"):
        q = np.array(res["q"])
        rel = q[:, 1:] - q[:, 1:].max(axis=1, keepdims=True)   # 0 = the phase the AI preferred
        fig = go.Figure(go.Heatmap(z=rel.T, x=q[:, 0] / 60, y=res.get("q_labels") or [f"Phase {i + 1}" for i in range(q.shape[1] - 1)],
                                   colorscale=[[0, "#f1f5f9"], [.5, "#93c5fd"], [1, "#16a34a"]], colorbar=dict(title="Q − best")))
        fig.update_layout(**PLOT, title="What the AI was thinking: value of each option over time (brightest = chosen)",
                          height=320, xaxis_title="minutes")
        st.plotly_chart(fig, width="stretch")
    else:
        st.caption("Run a simulation with the DQN controller to see its Q-values here.")

# =========================================================================== PREDICTION
with tab_pred:
    rp = C.RESULTS_DIR / f"regression_{scenario}.json"
    if not rp.exists():
        st.info("Run `python -m prediction.build_dataset` and `python -m prediction.train_regressors` for this intersection.")
    else:
        rj = json.loads(rp.read_text())
        st.markdown(f"""<div class="card"><h4>Predicting the queue {C.PREDICT_HORIZON_S} seconds ahead</h4>
<p>A supervised model that forecasts how many vehicles will be stopped in {C.PREDICT_HORIZON_S}s, from the current lane counts,
queues, speeds, waits and signal phase. Trained on {rj['n_train']:,} rows, tested on {rj['n_test']:,} rows from different days.
It supports planners by flagging congestion before it builds up; it is separate from the DQN controller.</p></div>""",
                    unsafe_allow_html=True)
        m = pd.DataFrame(rj["models"]).T
        cols = st.columns(len(m))
        acc = ["#64748b", "#0284c7", "#16a34a", "#7c3aed"]
        best = rj.get("best_model", "Random Forest")
        st.markdown('<div class="kpis" style="grid-template-columns:repeat(4,1fr)">' + "".join(
            kpi(name + (" ★" if name == best else ""), f"{row.MAE:.2f}", " MAE",
                f"RMSE {row.RMSE:.2f} · R² {row.R2:.3f}", acc[i % 4])
            for i, (name, row) in enumerate(m.iterrows())) + "</div>", unsafe_allow_html=True)
        p1, p2 = st.columns([1.6, 1])
        pp = C.RESULTS_DIR / f"regression_preds_{scenario}.csv"
        if pp.exists():
            pr = pd.read_csv(pp).head(150)
            fig = go.Figure()
            fig.add_scatter(y=pr.actual, name="actual", line=dict(color="#0f172a", width=2.2))
            fig.add_scatter(y=pr.linear, name="Linear Regression", line=dict(color="#0284c7", width=1.6, dash="dot"))
            fig.add_scatter(y=pr.forest, name="Random Forest", line=dict(color="#16a34a", width=1.8))
            if "boost" in pr:
                fig.add_scatter(y=pr.boost, name="Gradient Boosting", line=dict(color="#7c3aed", width=2))
            fig.update_layout(**PLOT, title="Predicted vs actual queue on test days (sample)", height=340,
                              xaxis_title="test sample", yaxis_title="stopped vehicles in 30 s")
            p1.plotly_chart(fig, width="stretch")
        nm = approach_names(scenario)
        amap = {f"A{i + 1}_": nm[a] + " " for i, a in enumerate(sorted(nm))}

        def pretty(f):
            for k, v in amap.items():
                f = f.replace(k, v)
            return f.replace("_", " ")
        imp = pd.Series({pretty(k): v for k, v in rj["rf_importance"].items()}).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#16a34a"))
        fig.update_layout(**PLOT, title="Random Forest – most useful features", height=340)
        p2.plotly_chart(fig, width="stretch")

        st.markdown('<div class="sec">Try it — what-if predictor</div>', unsafe_allow_html=True)
        from prediction.inference import InputError, load_bundle, predict as predict_queue

        def what_if():
            try:
                bundle = load_bundle(scenario)
            except (FileNotFoundError, InputError) as e:
                st.error(f"Queue predictor unavailable: {e}")
                return
            feats = bundle["features"]
            ds = pd.read_csv(C.DATA_DIR / f"regression_{scenario}.csv", usecols=feats)
            base = ds.median().to_dict()
            names = approach_names(scenario)
            aps = sorted(names)
            w = st.columns(len(aps))
            for i, ap in enumerate(aps):
                with w[i]:
                    st.markdown(f"**{names[ap]}**")
                    base[f"A{i + 1}_count"] = st.slider("vehicles", 0, 40, int(ds[f"A{i + 1}_count"].median()), key=f"c{i}")
                    base[f"A{i + 1}_halted"] = st.slider("stopped", 0, 40, int(ds[f"A{i + 1}_halted"].median()), key=f"h{i}")
            base.pop("halted_lag1", None); base.pop("halted_lag2", None)
            try:
                preds = predict_queue(scenario, base)      # validates input, same preprocessing as training
            except InputError as e:
                st.warning(f"⚠ {e} — adjust the sliders.")
                return
            stopped = sum(base[f"A{i + 1}_halted"] for i in range(len(aps)))
            p_lr, p_rf = preds["Linear Regression"], preds["Random Forest"]
            p_gb = preds.get("Gradient Boosting", p_rf)
            st.markdown('<div class="kpis" style="grid-template-columns:repeat(4,1fr)">' +
                        kpi("Stopped now", f"{stopped:.0f}", " veh", "", "#64748b") +
                        kpi("Linear Regression → in 30 s", f"{p_lr:.1f}", " veh", "", "#0284c7") +
                        kpi("Random Forest → in 30 s", f"{p_rf:.1f}", " veh", "", "#16a34a") +
                        kpi("Gradient Boosting → in 30 s", f"{p_gb:.1f}", " veh",
                            "⚠ congestion building" if p_gb > stopped * 1.15 else "✓ queue stable or clearing", "#7c3aed") +
                        "</div>", unsafe_allow_html=True)

        what_if()


# =========================================================================== CLASSIC AI
with tab_classic:
    from search_opt.model import LOST_S, evaluate_plan, load_junction
    from search_opt.search import ALGORITHMS, STEP_S, GOAL_Q
    from search_opt import csp as CSP
    from search_opt.optimize import genetic_algorithm, hill_climbing

    J = load_junction(scenario)
    phase_desc = [" + ".join(J.names[a] for a in J.phase_serves[p]) or "Pedestrians only" for p in range(J.n_phases)]

    st.markdown(f"""<div class="card"><h4>Search: plan the next green phases</h4>
<p>Given the queue on every road right now, find a sequence of {STEP_S}-second greens that clears every queue
(≤ {GOAL_Q} cars) at least once, while keeping total waiting low. State = (current phase, queues, which roads are cleared);
actions = pick a phase; switching costs {LOST_S}s (yellow + all-red + start-up). <b>BFS</b> and <b>DFS</b> are uninformed;
<b>Greedy First Search</b> uses h(n) = remaining queue only; <b>A*</b> uses g(n) + h(n) with an admissible h.</p></div>""",
                unsafe_allow_html=True)
    snap = None
    res_live = st.session_state.get("res")
    if res_live and res_live["scenario"] == scenario and res_live["frames"]:
        snap = res_live["frames"][len(res_live["frames"]) // 2]["q"]
    cols = st.columns(len(J.approaches) + 1)
    q0 = []
    for i, nm in enumerate(J.names):
        q0.append(float(cols[i].slider(f"{nm} queue", 0, 40, int(snap[i]) if snap else [18, 6, 12, 4][i % 4], key=f"sq{i}")))
    start_phase = cols[-1].selectbox("Current phase", list(range(J.n_phases)), format_func=lambda p: f"{p + 1}: {phase_desc[p]}")
    if snap:
        st.caption("Queues pre-filled from the middle of your last simulation run.")
    if st.button("🔎  Run BFS, DFS, Greedy First Search and A*"):
        st.session_state["search"] = [f(J, start_phase, tuple(q0)) for f in ALGORITHMS.values()]
    sres = st.session_state.get("search")
    if sres:
        tbl = pd.DataFrame([{"Algorithm": r.algorithm, "Found": "✓" if r.found else "✗", "Steps": len(r.plan),
                             "Total waiting (veh·s)": round(r.cost) if r.found else None, "Nodes expanded": r.expanded,
                             "Time (ms)": round(r.seconds * 1000, 1),
                             "Plan": " → ".join(f"P{p + 1}" for p in r.plan)} for r in sres])
        st.dataframe(tbl, width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Bar(x=tbl["Algorithm"], y=tbl["Nodes expanded"], marker_color=["#64748b", "#7c3aed", "#f59e0b", "#16a34a"],
                               text=tbl["Nodes expanded"], textposition="outside"))
        fig.update_layout(**PLOT, title="Nodes expanded (log scale) — informed search does far less work", height=320)
        fig.update_yaxes(type="log")
        c1.plotly_chart(fig, width="stretch")
        best = min((r for r in sres if r.found), key=lambda r: r.cost, default=None)
        if best:
            tr = np.array(best.trace)
            fig = go.Figure()
            for i, nm in enumerate(J.names):
                fig.add_scatter(x=np.arange(len(tr)) * STEP_S, y=tr[:, i], name=nm, mode="lines+markers",
                                line=dict(color=PALETTE[i % 6], width=2.5))
            fig.update_layout(**PLOT, title=f"Queues while following the {best.algorithm} plan", height=320,
                              xaxis_title="seconds", yaxis_title="stopped vehicles")
            c2.plotly_chart(fig, width="stretch")
        st.caption("Phases: " + " · ".join(f"P{p + 1} = {d}" for p, d in enumerate(phase_desc)))

    st.markdown(f"""<div class="card" style="margin-top:18px"><h4>Optimise a fixed-time signal plan</h4>
<p><b>CSP</b> (backtracking + MRV + forward checking) finds a plan that satisfies every rule: {CSP.G_MIN}–{CSP.G_MAX}s greens,
cycle {CSP.CYCLE_MIN}–{CSP.CYCLE_MAX}s, green shared in line with demand, no road red for too long.
<b>Hill climbing</b> improves the plan one ±{CSP.STEP}s step at a time (may stop at a local optimum).
<b>Genetic algorithm</b> evolves a population with selection, crossover and mutation.
All three score plans with a fast queue model; then test the winners in the real SUMO simulation.</p></div>""",
                unsafe_allow_html=True)
    if st.button("🧬  Run CSP, hill climbing and genetic algorithm"):
        dem = C.DEMAND_LEVELS[demand] if demand != "surge" else 1.2     # tune for the selected traffic level
        g_csp, csp_stats = CSP.solve(J)
        hp, hs, hh = hill_climbing(J, demand=dem)
        gp, gs, gh = genetic_algorithm(J, demand=dem)
        st.session_state["opt"] = {"plans": {"Default (30 s each)": [C.FIXED_GREEN_S] * J.n_phases, "CSP": g_csp,
                                             "Hill climbing": hp, "Genetic algorithm": gp},
                                   "hist": {"Hill climbing": hh, "Genetic algorithm": gh}, "csp": csp_stats, "dem": dem}
        st.session_state["opt_sumo"] = None
    opt = st.session_state.get("opt")
    if opt:
        rows = []
        for name, g in opt["plans"].items():
            chk = CSP.check(J, g, verbose=True)
            rows.append({"Plan": name, **{f"P{p + 1}": g[p] for p in range(J.n_phases)},
                         "Cycle (s)": sum(g) + LOST_S * len(g),
                         "Model avg wait (s)": round(evaluate_plan(J, g, opt.get("dem", 1.0)), 1),
                         "All constraints": "✓" if all(chk.values()) else "✗ " + ", ".join(k for k, v in chk.items() if not v)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(f"CSP search: {opt['csp']['assignments']} assignments, {opt['csp']['backtracks']} backtracks.")
        fig = go.Figure()
        for (name, h), c in zip(opt["hist"].items(), ["#0284c7", "#16a34a"]):
            fig.add_scatter(y=h, name=name, mode="lines+markers", line=dict(color=c, width=2.5))
        fig.update_layout(**PLOT, title="Convergence (model average wait per vehicle)", height=300,
                          xaxis_title="iteration / generation", yaxis_title="s")
        st.plotly_chart(fig, width="stretch")
        if st.button("🚦  Test these plans in SUMO (10 min, current sidebar settings)"):
            out = []
            bar = st.progress(0.0)
            for k, (name, g) in enumerate(opt["plans"].items()):
                bar.progress(k / len(opt["plans"]), text=f"Simulating {name}…")
                env = TrafficEnv(scenario, demand, seed, fairness=fair_on, ambulance_priority=amb_on, duration_s=600,
                                 protected_turns=prot_on)
                sm = env.run(FixedTime(list(g)))
                out.append({"Plan": name, "Avg wait (s)": round(sm["avg_wait_s"], 1),
                            "Longest wait (s)": sm["max_wait_s"], "Vehicles served": sm["vehicles_served"]})
            bar.empty()
            st.session_state["opt_sumo"] = pd.DataFrame(out)
        if st.session_state.get("opt_sumo") is not None:
            d = st.session_state["opt_sumo"]
            fig = go.Figure(go.Bar(x=d["Plan"], y=d["Avg wait (s)"], marker_color=["#dc2626", "#f59e0b", "#0284c7", "#16a34a"],
                                   text=d["Avg wait (s)"], textposition="outside"))
            fig.update_layout(**PLOT, title="Real SUMO result: average wait per vehicle", height=320)
            st.plotly_chart(fig, width="stretch")
            st.dataframe(d, width="stretch", hide_index=True)
            st.caption("The optimisers use a simplified queue model, so the real simulation can rank plans differently "
                       "(start-up delays, turning conflicts, spill-back). This model-vs-reality gap is one reason the "
                       "learning-based DQN, trained inside SUMO itself, does better than any fixed plan.")


# =========================================================================== DATA
with tab_data:
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(f"""<div class="card"><h4>Data sources</h4><ul>
<li><b>Six junction layouts</b> — a 4-way crossroads, a 3-way T-junction, a one-way street crossing a two-way road,
a two-way road with a signalised pedestrian crossing (all built with SUMO netconvert), and two real junctions from the
<b>RESCO benchmark</b> (Cologne, Ingolstadt; Pi-Star Lab, CC BY-NC-SA 3.0) with sidewalks and zebra crossings added at the signal.</li>
<li><b>Pedestrians</b> — people walk between the arms of each junction (≈120–420 per hour depending on the layout) and
use the zebra crossings. Their walk signal is green only when no traffic enters from, or drives straight into, the
road they cross; turning vehicles must give way to them.</li>
<li><b>SUMO</b> microscopic simulator — moves every vehicle; Python reads it and sets the lights through TraCI.</li>
<li><b>Mixed traffic</b> — trips re-typed as {', '.join(f"{k} {int(v * 100)}%" for k, v in C.VEHICLE_MIX.items())},
plus ≈{C.AMBULANCES_PER_HOUR} ambulances per hour.</li>
<li><b>Demand levels</b> — low ×0.6, normal ×1.0, rush hour ×1.4, sudden surge (one approach doubled for 15 min).</li>
<li><b>Seeds</b> — training days {C.SEEDS['train'][0]}–{C.SEEDS['train'][-1]}, validation {C.SEEDS['val'][0]}–{C.SEEDS['val'][-1]},
test {C.SEEDS['test'][0]}–{C.SEEDS['test'][-1]} (never seen during training).</li></ul></div>""", unsafe_allow_html=True)
    with d2:
        st.markdown("""<div class="card"><h4>Limitations</h4><ul>
<li>All observations come from simulation, not real sensors; real detectors are noisier.</li>
<li>Vehicle mix and ambulance timing are our assumptions on top of RESCO demand.</li>
<li>Pedestrian volumes are our assumptions; weather and cyclists on bike lanes are not modelled.</li>
<li>A strict “protected left turns only” mode exists in the code but is not offered: on these layouts it adds two
arrow phases and roughly triples waiting for every controller.</li>
<li>One intersection is controlled; neighbouring signals are not coordinated in this version.</li>
<li>Results are averages over simulated days and may differ on real roads.</li></ul></div>""", unsafe_allow_html=True)
    sl = C.DATA_DIR / f"step_logs_{scenario}.csv"
    if sl.exists():
        st.markdown('<div class="sec">Step-log dataset (one row every 5 s)</div>', unsafe_allow_html=True)
        df = pd.read_csv(sl, nrows=3000)
        st.dataframe(df.head(200), width="stretch", height=300)
        st.caption(f"Columns A1..An = approaches ({', '.join(f'A{i + 1} = {approach_names(scenario)[a]}' for i, a in enumerate(sorted(approach_names(scenario))))}).")
        with open(sl, "rb") as f:
            st.download_button("⬇ Download full step logs (CSV)", f, file_name=sl.name)
        rg = C.DATA_DIR / f"regression_{scenario}.csv"
        if rg.exists():
            with open(rg, "rb") as f:
                st.download_button("⬇ Download regression dataset (CSV)", f, file_name=rg.name)
