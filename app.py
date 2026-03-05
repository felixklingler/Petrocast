"""
PETROCAST — Oil Price Monte Carlo Simulator
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
from datetime import datetime

st.set_page_config(
    page_title="PETROCAST · Oil Monte Carlo",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from core.polymarket import search_markets_for_topic, TOPIC_KEYWORDS
from core.simulation import run_simulation, MAX_SIMS
from core.claude_agent import summarize_market, match_market_to_topic, generate_scenario_commentary
from utils.charts import chart_comparison_histogram, chart_timeseries
from utils.export import build_excel

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&family=Bebas+Neue&display=swap');
:root{--amber:#f0a500;--amber2:#ffc84a;--blue:#4fa3e0;--red:#e05252;--green:#3dd68c;--bg:#080a0c;--bg2:#0d1117;--bg3:#141b22;--border:#1e2d3d;--text:#c9d1d9;--muted:#4a5568;}
html,body,[data-testid="stAppViewContainer"]{background-color:var(--bg)!important;font-family:'Courier Prime',monospace!important;color:var(--text)!important;}
[data-testid="stHeader"]{background:transparent!important;}
.petro-header{display:flex;align-items:baseline;gap:16px;border-bottom:1px solid var(--border);padding-bottom:16px;margin-bottom:24px;}
.petro-logo{font-family:'Bebas Neue',cursive;font-size:42px;letter-spacing:6px;color:var(--amber);line-height:1;}
.petro-sub{font-size:11px;color:var(--muted);letter-spacing:2px;text-transform:uppercase;}
.stage-bar{display:flex;gap:0;margin-bottom:28px;border:1px solid var(--border);}
.stage-pill{padding:9px 20px;font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--muted);border-right:1px solid var(--border);background:var(--bg2);}
.stage-pill.active{color:var(--amber);background:rgba(240,165,0,0.06);}
.stage-pill.done{color:var(--green);}
.info-box{background:var(--bg2);border:1px solid var(--border);border-left:3px solid var(--amber);padding:14px 18px;margin:12px 0;font-size:13px;line-height:1.7;border-radius:0 2px 2px 0;}
.info-box.blue{border-left-color:var(--blue);}
.info-box.green{border-left-color:var(--green);}
.market-card{background:var(--bg3);border:1px solid var(--border);padding:14px 16px;margin-bottom:10px;border-radius:2px;}
.market-q{font-size:13px;color:var(--text);margin-bottom:8px;line-height:1.5;}
.market-meta{display:flex;gap:16px;font-size:10px;letter-spacing:1px;flex-wrap:wrap;}
.tag-blue{color:var(--blue);background:rgba(79,163,224,0.1);border:1px solid rgba(79,163,224,0.2);padding:2px 8px;border-radius:2px;}
.tag-amber{color:var(--amber);background:rgba(240,165,0,0.1);border:1px solid rgba(240,165,0,0.2);padding:2px 8px;border-radius:2px;}
.tag-green{color:var(--green);background:rgba(61,214,140,0.1);border:1px solid rgba(61,214,140,0.2);padding:2px 8px;border-radius:2px;}
.tag-red{color:var(--red);background:rgba(224,82,82,0.1);border:1px solid rgba(224,82,82,0.2);padding:2px 8px;border-radius:2px;}
.tag-muted{color:var(--muted);background:rgba(74,85,104,0.1);border:1px solid rgba(74,85,104,0.2);padding:2px 8px;border-radius:2px;}
.section-title{font-family:'Bebas Neue',cursive;font-size:16px;letter-spacing:4px;color:var(--amber);border-bottom:1px solid var(--border);padding-bottom:8px;margin:20px 0 14px 0;}
.stButton>button{background:var(--amber)!important;color:#000!important;font-family:'Bebas Neue',cursive!important;font-size:16px!important;letter-spacing:3px!important;border:none!important;border-radius:2px!important;padding:10px 28px!important;}
.stButton>button:hover{background:var(--amber2)!important;}
.stSlider label,.stNumberInput label,.stSelectbox label,.stTextInput label{font-size:10px!important;letter-spacing:2px!important;text-transform:uppercase!important;color:var(--muted)!important;}
div[data-testid="stNumberInput"] input,div[data-testid="stTextInput"] input{background:var(--bg3)!important;border:1px solid var(--border)!important;color:var(--text)!important;font-family:'Courier Prime',monospace!important;border-radius:2px!important;}
.stProgress>div>div{background:var(--amber)!important;}
.stTabs [data-baseweb="tab"]{font-family:'Courier Prime',monospace!important;font-size:11px!important;letter-spacing:2px!important;text-transform:uppercase!important;color:var(--muted)!important;}
.stTabs [aria-selected="true"]{color:var(--amber)!important;border-bottom-color:var(--amber)!important;}
hr{border-color:var(--border)!important;}
</style>
""", unsafe_allow_html=True)

TOPICS = [
    {"id": "middle_east",  "label": "Middle East Conflict Escalation"},
    {"id": "us_politics",  "label": "US Political Instability"},
    {"id": "recession",    "label": "Global Recession Probability"},
    {"id": "china_taiwan", "label": "China-Taiwan Tensions"},
    {"id": "oil_shock",    "label": "Oil / Energy Price Shock"},
    {"id": "fed_rates",    "label": "Fed Rate Path (Hawkish)"},
]

def _init_state():
    defaults = {
        "stage": "config",
        "config": {},
        "topic_states": {},
        "current_topic_idx": 0,
        "baseline_result": None,
        "user_result": None,
        "commentary": "",
        "topic_data_export": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

def fmt_price(v): return f"${v:.2f}" if v else "—"
def fmt_pct(v):   return f"{v*100:.1f}%" if v is not None else "—"
def fmt_days(v):  return f"{v:.1f}d" if v else "—"

def render_header():
    st.markdown('<div class="petro-header"><div class="petro-logo">PETROCAST</div><div class="petro-sub">Oil Price Monte Carlo Simulator · Polymarket Intelligence</div></div>', unsafe_allow_html=True)

def render_stage_bar(active):
    stages = [("config","01 · Config"),("onboard","02 · Calibration"),("simulate","03 · Simulation"),("results","04 · Results")]
    order = [s[0] for s in stages]
    active_idx = order.index(active)
    pills = ""
    for i,(key,label) in enumerate(stages):
        cls = "active" if key==active else ("done" if i<active_idx else "")
        pills += f'<div class="stage-pill {cls}">{label}</div>'
    st.markdown(f'<div class="stage-bar">{pills}</div>', unsafe_allow_html=True)

def page_config():
    render_header(); render_stage_bar("config")
    st.markdown('<div class="section-title">Simulation Parameters</div>', unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        metric = st.selectbox("Oil Metric", ["WTI Crude","Brent Crude","Both WTI & Brent","Custom Index"])
        spot   = st.number_input("Current Spot Price (USD/bbl)", min_value=1.0, max_value=500.0, value=72.50, step=0.50, format="%.2f")
    with col2:
        horizon = st.number_input("Projection Horizon (months)", min_value=1, max_value=60, value=12)
        n_sims  = st.number_input(f"Number of Simulations (max {MAX_SIMS:,})", min_value=1000, max_value=MAX_SIMS, value=100000, step=10000)
    st.markdown('<div class="section-title">Polymarket Filter</div>', unsafe_allow_html=True)
    min_hours = st.slider("Minimum hours remaining on market (filter expiring bets)", min_value=0, max_value=720, value=24, step=6)
    st.markdown("")
    if st.button("BEGIN CALIBRATION →"):
        st.session_state.config = {"metric":metric,"spot":spot,"horizon":float(horizon),"n_sims":int(n_sims),"min_hours":float(min_hours)}
        st.session_state.stage = "onboard"
        st.session_state.current_topic_idx = 0
        st.session_state.topic_states = {}
        st.rerun()

def page_onboard():
    render_header(); render_stage_bar("onboard")
    cfg = st.session_state.config
    idx = st.session_state.current_topic_idx
    topic = TOPICS[idx]; tid = topic["id"]
    st.markdown(f'<div class="section-title">Sentiment Calibration · Topic {idx+1} of {len(TOPICS)}</div>', unsafe_allow_html=True)
    st.progress(idx / len(TOPICS))

    if tid not in st.session_state.topic_states:
        with st.spinner(f"Fetching live Polymarket markets for: {topic['label']}..."):
            keywords = TOPIC_KEYWORDS.get(tid, [topic["label"]])
            markets = search_markets_for_topic(keywords=keywords, min_hours_remaining=cfg["min_hours"], top_n=6,
                                               topic_id=tid)
        if not markets:
            st.session_state.topic_states[tid] = {"markets":[],"selected_idx":None,"market_prob":None,"user_prob":0.40,"overridden":True,"summary":"","market_question":"No market found","days_remaining":None,"label":topic["label"]}
        else:
            with st.spinner("Claude is matching the best market to this topic..."):
                best_idx = match_market_to_topic(topic["label"], markets)
                best = markets[best_idx]
                summary = summarize_market(best)
            st.session_state.topic_states[tid] = {"markets":markets,"selected_idx":best_idx,"market_prob":best["probability"],"user_prob":best["probability"],"overridden":False,"summary":summary,"market_question":best["question"],"days_remaining":best.get("days_remaining"),"volume":best.get("volume",0),"label":topic["label"]}
        st.rerun()

    ts = st.session_state.topic_states[tid]
    markets = ts.get("markets", [])
    mq = ts.get("market_question", "")
    mp = ts["market_prob"]

    # ── Prominent market question card ────────────────────────────────────
    if mq and mq != "No market found":
        st.markdown(f"""
        <div style="background:var(--bg3);border:1px solid var(--border);border-left:4px solid var(--amber);padding:20px 24px;margin:16px 0;border-radius:0 2px 2px 0;">
            <div style="font-size:9px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;margin-bottom:10px;">POLYMARKET QUESTION</div>
            <div style="font-size:17px;color:var(--text);line-height:1.5;font-weight:700;margin-bottom:16px;">{mq}</div>
            <div style="display:flex;gap:32px;flex-wrap:wrap;">
                <div>
                    <div style="font-size:9px;color:var(--muted);letter-spacing:2px;text-transform:uppercase;margin-bottom:4px;">Market Probability</div>
                    <div style="font-family:'Bebas Neue',cursive;font-size:36px;color:var(--amber);">{f"{mp*100:.1f}%" if mp is not None else "N/A"}</div>
                </div>
                <div>
                    <div style="font-size:9px;color:var(--muted);letter-spacing:2px;text-transform:uppercase;margin-bottom:4px;">Days Remaining</div>
                    <div style="font-family:'Bebas Neue',cursive;font-size:36px;color:var(--blue);">{f"{ts.get('days_remaining',0):.1f}d" if ts.get('days_remaining') else "—"}</div>
                </div>
                <div>
                    <div style="font-size:9px;color:var(--muted);letter-spacing:2px;text-transform:uppercase;margin-bottom:4px;">Volume</div>
                    <div style="font-family:'Bebas Neue',cursive;font-size:36px;color:var(--text);">${ts.get('volume',0):,.0f}</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="info-box">No live Polymarket market found for <strong>{topic["label"]}</strong>. Enter your own probability below.</div>', unsafe_allow_html=True)

    # ── Claude summary ────────────────────────────────────────────────────
    if ts.get("summary"):
        st.markdown(f'<div class="info-box blue">🔵 {ts["summary"]}</div>', unsafe_allow_html=True)

    # ── Market switcher (if multiple found) ───────────────────────────────
    if markets and len(markets) > 1:
        st.markdown('<div class="section-title" style="font-size:12px">Switch Market</div>', unsafe_allow_html=True)
        market_options = [f"{m['question'][:80]}{'...' if len(m['question'])>80 else ''} | {fmt_pct(m['probability'])} | {fmt_days(m.get('days_remaining'))} left" for m in markets]
        selected = st.selectbox("Claude pre-selected the best match — switch if needed", options=range(len(markets)), format_func=lambda i: market_options[i], index=ts["selected_idx"] or 0, key=f"sel_{tid}")
        if selected != ts["selected_idx"]:
            chosen = markets[selected]
            ts["selected_idx"] = selected; ts["market_prob"] = chosen["probability"]
            ts["market_question"] = chosen["question"]; ts["days_remaining"] = chosen.get("days_remaining")
            ts["volume"] = chosen.get("volume", 0)
            if not ts["overridden"]: ts["user_prob"] = chosen["probability"]
            st.rerun()

    # ── Agree / Disagree ─────────────────────────────────────────────────
    st.markdown("---")
    if mp is not None:
        col1, col2 = st.columns([1, 3])
        with col1:
            agree = st.radio("Do you agree with this probability?", ["Agree", "Disagree"], key=f"agree_{tid}", horizontal=True)
        if agree == "Disagree":
            with col2:
                user_pct = st.slider("Your probability estimate", min_value=0, max_value=100, value=int((ts.get("user_prob") or mp)*100), step=1, format="%d%%", key=f"pct_{tid}")
                ts["user_prob"] = user_pct / 100.0; ts["overridden"] = True
            st.markdown(f'<div class="info-box" style="border-left-color:var(--red);">⚡ Override: Market={fmt_pct(mp)} → Your belief={fmt_pct(ts["user_prob"])} <span class="tag-red">OVERRIDDEN</span></div>', unsafe_allow_html=True)
        else:
            ts["user_prob"] = mp; ts["overridden"] = False
            st.markdown(f'<div class="info-box green">✓ Accepted market probability: {fmt_pct(mp)} <span class="tag-green">ACCEPTED</span></div>', unsafe_allow_html=True)
    else:
        user_pct = st.slider("Your probability estimate", min_value=0, max_value=100, value=40, step=1, format="%d%%", key=f"pct_{tid}")
        ts["user_prob"] = user_pct / 100.0; ts["overridden"] = True

    # ── Completed topics summary ──────────────────────────────────────────
    done_topics = [(TOPICS[i], st.session_state.topic_states.get(TOPICS[i]["id"])) for i in range(idx) if TOPICS[i]["id"] in st.session_state.topic_states]
    if done_topics:
        st.markdown('<div class="section-title" style="font-size:12px">Completed Topics</div>', unsafe_allow_html=True)
        for t, ts_done in done_topics:
            if ts_done:
                tag = '<span class="tag-red">OVERRIDDEN</span>' if ts_done.get("overridden") else '<span class="tag-green">ACCEPTED</span>'
                st.markdown(f'<div class="market-card"><div class="market-q">{t["label"]}</div><div class="market-meta"><span class="tag-blue">MKT {fmt_pct(ts_done.get("market_prob"))}</span><span class="tag-amber">YOU {fmt_pct(ts_done.get("user_prob"))}</span>{tag}</div></div>', unsafe_allow_html=True)

    # ── Navigation ────────────────────────────────────────────────────────
    st.markdown("")
    col1, col2 = st.columns([1, 5])
    with col1:
        lbl = "NEXT TOPIC →" if idx < len(TOPICS)-1 else "RUN SIMULATION →"
        if st.button(lbl):
            if idx < len(TOPICS)-1: st.session_state.current_topic_idx += 1; st.rerun()
            else: st.session_state.stage = "simulate"; st.rerun()
    with col2:
        if idx > 0 and st.button("← Back"):
            st.session_state.current_topic_idx -= 1; st.rerun()

def page_simulate():
    render_header(); render_stage_bar("simulate")
    cfg = st.session_state.config
    st.markdown('<div class="section-title">Monte Carlo Engine</div>', unsafe_allow_html=True)
    market_probs = {}; user_probs = {}
    for t in TOPICS:
        ts = st.session_state.topic_states.get(t["id"], {})
        mp = ts.get("market_prob") or 0.40
        up = ts.get("user_prob") or mp
        market_probs[t["id"]] = mp; user_probs[t["id"]] = up
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Metric", cfg["metric"]); c2.metric("Spot Price", f"${cfg['spot']:.2f}")
    c3.metric("Horizon", f"{cfg['horizon']:.0f} months"); c4.metric("Simulations", f"{cfg['n_sims']:,}")
    st.markdown("")
    if st.button("▶ LAUNCH SIMULATION"):
        pb = st.progress(0); status = st.empty()
        status.markdown("*Running Polymarket baseline simulation...*"); pb.progress(15)
        baseline = run_simulation(S0=cfg["spot"], horizon_months=cfg["horizon"], n_sims=cfg["n_sims"], topic_probs=market_probs, seed=42)
        pb.progress(55); status.markdown("*Running your calibrated simulation...*")
        user_res = run_simulation(S0=cfg["spot"], horizon_months=cfg["horizon"], n_sims=cfg["n_sims"], topic_probs=user_probs, seed=99)
        pb.progress(85); status.markdown("*Generating analyst commentary...*")
        overrides = {t["id"]: {"label":t["label"],"market_prob":market_probs[t["id"]],"user_prob":user_probs[t["id"]],"overridden":st.session_state.topic_states.get(t["id"],{}).get("overridden",False)} for t in TOPICS}
        commentary = generate_scenario_commentary(metric=cfg["metric"], horizon_months=cfg["horizon"], spot_price=cfg["spot"], baseline_stats=baseline.stats, user_stats=user_res.stats, topic_overrides=overrides)
        pb.progress(100)
        topic_data_export = [{"label":t["label"],"market_question":st.session_state.topic_states.get(t["id"],{}).get("market_question",""),"market_prob":market_probs[t["id"]],"user_prob":user_probs[t["id"]],"overridden":st.session_state.topic_states.get(t["id"],{}).get("overridden",False),"days_remaining":st.session_state.topic_states.get(t["id"],{}).get("days_remaining")} for t in TOPICS]
        st.session_state.baseline_result = baseline; st.session_state.user_result = user_res
        st.session_state.commentary = commentary; st.session_state.topic_data_export = topic_data_export
        st.session_state.stage = "results"; st.rerun()

def page_results():
    render_header(); render_stage_bar("results")
    cfg = st.session_state.config; baseline = st.session_state.baseline_result; user_res = st.session_state.user_result
    if st.session_state.commentary:
        st.markdown(f'<div class="info-box">📊 <strong>Analyst Note —</strong> {st.session_state.commentary}</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Simulation Statistics · Your Scenario</div>', unsafe_allow_html=True)
    cols = st.columns(6)
    for col,(lbl,key) in zip(cols,[("P5 Bear","p5"),("P25","p25"),("P50 Median","p50"),("Mean","mean"),("P75","p75"),("P95 Bull","p95")]):
        col.metric(lbl, fmt_price(user_res.stats[key]))
    tab1,tab2,tab3 = st.tabs(["📈 Time-Series Projection","📊 Distribution Comparison","🗂 Inputs & Parameters"])
    with tab1:
        st.plotly_chart(chart_timeseries(baseline=baseline, user=user_res, spot_price=cfg["spot"], horizon_months=cfg["horizon"], metric=cfg["metric"]), use_container_width=True)
    with tab2:
        st.plotly_chart(chart_comparison_histogram(baseline=baseline, user=user_res, spot_price=cfg["spot"], metric=cfg["metric"]), use_container_width=True)
        st.markdown('<div class="section-title" style="font-size:13px">Scenario Comparison</div>', unsafe_allow_html=True)
        col1,col2 = st.columns(2)
        for col,res,label in [(col1,baseline,"Polymarket Baseline"),(col2,user_res,"Your Scenario")]:
            with col:
                st.markdown(f"**{label}**")
                for lbl,val in [("P5 Bear",res.stats["p5"]),("P25",res.stats["p25"]),("Median",res.stats["p50"]),("Mean",res.stats["mean"]),("P75",res.stats["p75"]),("P95 Bull",res.stats["p95"]),("Std Dev",res.stats["std"])]:
                    c1,c2 = st.columns([2,1]); c1.caption(lbl); c2.markdown(f"**{fmt_price(val)}**")
    with tab3:
        st.markdown('<div class="section-title" style="font-size:13px">Probability Inputs</div>', unsafe_allow_html=True)
        for t in TOPICS:
            ts = st.session_state.topic_states.get(t["id"], {})
            mp = ts.get("market_prob"); up = ts.get("user_prob") or mp; ov = ts.get("overridden",False)
            tag = '<span class="tag-red">OVERRIDDEN</span>' if ov else '<span class="tag-green">ACCEPTED</span>'
            mq = (ts.get("market_question","") or "")[:80]; dr = ts.get("days_remaining")
            st.markdown(f'<div class="market-card"><div class="market-q">{t["label"]}</div><div style="font-size:11px;color:var(--muted);margin-bottom:8px">{mq}</div><div class="market-meta"><span class="tag-blue">MKT {fmt_pct(mp)}</span><span class="tag-amber">YOU {fmt_pct(up)}</span>{"<span class=\'tag-muted\'>" + fmt_days(dr) + " left</span>" if dr else ""}{tag}</div></div>', unsafe_allow_html=True)
        st.markdown("---")
        c1,c2 = st.columns(2)
        c1.metric("Baseline Drift", f"{baseline.params['mu']*100:.2f}%"); c1.metric("Baseline Vol", f"{baseline.params['sigma']*100:.2f}%")
        c2.metric("User Drift", f"{user_res.params['mu']*100:.2f}%"); c2.metric("User Vol", f"{user_res.params['sigma']*100:.2f}%")
    st.markdown("---")
    col1,col2,col3 = st.columns([1,1,3])
    with col1:
        xlsx = build_excel(baseline=baseline, user=user_res, metric=cfg["metric"], horizon_months=cfg["horizon"], spot_price=cfg["spot"], topic_data=st.session_state.topic_data_export)
        st.download_button(label="↓ EXPORT EXCEL", data=xlsx, file_name=f"petrocast_{cfg['metric'].replace(' ','_')}_{cfg['horizon']:.0f}m_{datetime.now().strftime('%Y%m%d')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with col2:
        if st.button("↺ NEW SIMULATION"):
            for key in ["stage","config","topic_states","current_topic_idx","baseline_result","user_result","commentary","topic_data_export"]:
                if key in st.session_state: del st.session_state[key]
            _init_state(); st.rerun()
    with col3:
        st.caption(f"⬡ {cfg['n_sims']:,} simulations · GBM model · {cfg['metric']} · {cfg['horizon']:.0f}M horizon · PETROCAST")

stage = st.session_state.get("stage","config")
if   stage == "config":   page_config()
elif stage == "onboard":  page_onboard()
elif stage == "simulate": page_simulate()
elif stage == "results":  page_results()