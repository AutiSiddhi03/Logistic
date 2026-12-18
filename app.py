"""
STUDENT RISK RADAR  -  a neon "mission control" front-end for logistic.pkl
Run locally :  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Student Risk Radar",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ───────────────────────── CONFIG (edit here) ─────────────────────────
MODEL_PATH = Path(__file__).parent / "logistic.pkl"
POSITIVE_LABEL = "AT-RISK"      # what class 1 means
NEGATIVE_LABEL = "ON TRACK"     # what class 0 means
GPA_MAX = 10.0                  # change to 4.0 if your GPAs are on a 4-point scale

# name: (label, icon, min, max, step, default)
FEATURES = {
    "scholarship":             ("Scholarship", "🎓", 0, 1, 1, 0),
    "high_school_gpa":         ("High-school GPA", "📘", 0.0, GPA_MAX, 0.1, round(GPA_MAX * 0.75, 1)),
    "admission_score":         ("Admission score", "🧭", 0, 100, 1, 70),
    "attendance_pct":          ("Attendance %", "📍", 0, 100, 1, 80),
    "study_hours_week":        ("Study hrs / week", "⏳", 0, 60, 1, 15),
    "part_time_job_hours":     ("Part-time job hrs / week", "💼", 0, 40, 1, 5),
    "lms_logins_week":         ("LMS logins / week", "💻", 0, 50, 1, 10),
    "stress_index":            ("Stress index", "🌡️", 0.0, 10.0, 0.5, 5.0),
    "sem1_gpa":                ("Semester 1 GPA", "1️⃣", 0.0, GPA_MAX, 0.1, round(GPA_MAX * 0.7, 1)),
    "sem1_credits_passed_pct": ("Sem 1 credits passed %", "✅", 0, 100, 1, 85),
    "sem2_gpa":                ("Semester 2 GPA", "2️⃣", 0.0, GPA_MAX, 0.1, round(GPA_MAX * 0.7, 1)),
    "final_gpa":               ("Final GPA", "🏁", 0.0, GPA_MAX, 0.1, round(GPA_MAX * 0.7, 1)),
}
GROUPS = [
    ("01 · ORIGIN", "Where the journey started", ["scholarship", "high_school_gpa", "admission_score"]),
    ("02 · HABITS", "Daily rhythm & wellbeing", ["attendance_pct", "study_hours_week", "part_time_job_hours",
                                                 "lms_logins_week", "stress_index"]),
    ("03 · RESULTS", "Academic performance so far", ["sem1_gpa", "sem1_credits_passed_pct", "sem2_gpa", "final_gpa"]),
]
PRESETS = {
    "star": dict(scholarship=True, high_school_gpa=round(GPA_MAX * .9, 1), admission_score=88, attendance_pct=95,
                 study_hours_week=25, part_time_job_hours=2, lms_logins_week=25, stress_index=3.0,
                 sem1_gpa=round(GPA_MAX * .9, 1), sem1_credits_passed_pct=100, sem2_gpa=round(GPA_MAX * .92, 1),
                 final_gpa=round(GPA_MAX * .93, 1)),
    "struggle": dict(scholarship=False, high_school_gpa=round(GPA_MAX * .6, 1), admission_score=55, attendance_pct=55,
                     study_hours_week=5, part_time_job_hours=25, lms_logins_week=3, stress_index=8.0,
                     sem1_gpa=round(GPA_MAX * .5, 1), sem1_credits_passed_pct=50, sem2_gpa=round(GPA_MAX * .48, 1),
                     final_gpa=round(GPA_MAX * .45, 1)),
    "average": {k: (bool(v[5]) if k == "scholarship" else v[5]) for k, v in FEATURES.items()},
}

# ───────────────────────── STYLE ─────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;500;700&family=JetBrains+Mono:wght@400;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Space Grotesk', sans-serif; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.stApp { background: #07070F; }
.stApp::before {
  content: ""; position: fixed; inset: -25%; z-index: 0; pointer-events: none;
  background:
    radial-gradient(40% 35% at 20% 25%, rgba(139,92,255,.30), transparent 60%),
    radial-gradient(35% 30% at 80% 20%, rgba(0,229,255,.22), transparent 60%),
    radial-gradient(40% 35% at 70% 85%, rgba(255,61,154,.20), transparent 60%);
  animation: drift 16s ease-in-out infinite alternate;
}
.stApp::after {
  content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none; opacity: .5;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 46px 46px;
  mask-image: radial-gradient(ellipse at center, #000 30%, transparent 75%);
}
@keyframes drift { from { transform: translate3d(-3%, -2%, 0) scale(1); } to { transform: translate3d(3%, 3%, 0) scale(1.12); } }
.block-container { position: relative; z-index: 1; padding-top: 1.6rem; max-width: 1280px; }

/* HERO */
.hero { text-align: center; padding: 1.2rem 0 1.6rem; }
.hero .tag { display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: .72rem; letter-spacing: .28em;
  color: #00E5FF; border: 1px solid rgba(0,229,255,.4); padding: .35rem .9rem; border-radius: 999px;
  background: rgba(0,229,255,.07); box-shadow: 0 0 22px rgba(0,229,255,.18); }
.hero h1 { font-size: clamp(2.4rem, 6vw, 4.4rem); font-weight: 700; line-height: 1.02; margin: .9rem 0 .4rem; letter-spacing: -.03em;
  background: linear-gradient(100deg, #fff 10%, #B79CFF 40%, #00E5FF 70%, #FF3D9A 100%); background-size: 200% auto;
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; animation: shine 6s linear infinite; }
@keyframes shine { to { background-position: 200% center; } }
.hero p { color: #9C98C9; font-size: 1.05rem; max-width: 640px; margin: 0 auto; }

/* GLASS CARDS (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(145deg, rgba(255,255,255,.07), rgba(255,255,255,.02));
  border: 1px solid rgba(255,255,255,.10) !important; border-radius: 22px !important;
  backdrop-filter: blur(16px); box-shadow: 0 12px 40px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.08);
  transition: border-color .3s, transform .3s;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: rgba(139,92,255,.45) !important; }
.sec-title { font-family: 'JetBrains Mono', monospace; font-size: .78rem; letter-spacing: .22em; color: #B79CFF; font-weight: 700; }
.sec-sub { color: #8F8BBE; font-size: .88rem; margin-bottom: .6rem; }

/* WIDGETS */
label, .stSlider label p, .stToggle label p { color: #D9D5FF !important; font-weight: 500 !important; font-size: .9rem !important; }
[data-testid="stSlider"] [role="slider"] { box-shadow: 0 0 14px rgba(139,92,255,.9); }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: #6C68A0 !important; font-family: 'JetBrains Mono', monospace; }
.stButton > button, .stDownloadButton > button {
  border-radius: 14px; border: 1px solid rgba(255,255,255,.14); color: #fff; font-weight: 600; width: 100%;
  background: linear-gradient(135deg, rgba(139,92,255,.35), rgba(0,229,255,.18)); transition: all .25s;
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); border-color: #8B5CFF; box-shadow: 0 8px 26px rgba(139,92,255,.45); color:#fff; }

/* VERDICT */
.verdict { text-align: center; padding: .4rem 0 .2rem; }
.verdict .lbl { font-family: 'JetBrains Mono', monospace; font-size: .7rem; letter-spacing: .3em; color: #8F8BBE; }
.verdict .big { font-size: 2.7rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.1; }
.verdict .msg { color: #B9B5E6; font-size: .95rem; margin-top: .3rem; }
.chips { display: flex; flex-wrap: wrap; gap: .45rem; justify-content: center; margin-top: .8rem; }
.chip { font-family: 'JetBrains Mono', monospace; font-size: .74rem; padding: .3rem .7rem; border-radius: 999px;
  border: 1px solid; background: rgba(255,255,255,.04); }
.chip.bad { color: #FF6B8B; border-color: rgba(255,107,139,.45); }
.chip.good { color: #2EE6A6; border-color: rgba(46,230,166,.45); }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] { background: rgba(255,255,255,.04); border-radius: 12px; padding: .5rem 1.1rem; color: #B9B5E6; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, rgba(139,92,255,.5), rgba(0,229,255,.25)); color: #fff; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.foot { text-align: center; color: #5E5A8C; font-family: 'JetBrains Mono', monospace; font-size: .72rem; letter-spacing: .15em; margin: 2.2rem 0 .5rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ───────────────────────── MODEL ─────────────────────────
@st.cache_resource(show_spinner="Booting model…")
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:  # noqa
    st.error(f"Could not load `logistic.pkl`: {e}")
    st.stop()

ORDER = list(getattr(model, "feature_names_in_", FEATURES.keys()))
COEF = dict(zip(ORDER, model.coef_[0]))
LABEL = {k: v[0] for k, v in FEATURES.items()}


# ───────────────────────── STATE ─────────────────────────
def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"f_{k}"] = v


for _k, _v in PRESETS["average"].items():
    st.session_state.setdefault(f"f_{_k}", _v)


# ───────────────────────── HERO ─────────────────────────
st.markdown(
    """
<div class="hero">
<span class="tag">◉ LOGISTIC REGRESSION · LIVE INFERENCE</span>
<h1>Student Risk Radar</h1>
<p>Move the sliders and watch the model re-score a student in real time — probability, drivers and profile shape, all in one cockpit.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Preset row
pc = st.columns([1, 1, 1, 2.2])
pc[0].button("🌟 Star student", on_click=apply_preset, args=("star",))
pc[1].button("⚠️ Struggling", on_click=apply_preset, args=("struggle",))
pc[2].button("↺ Reset", on_click=apply_preset, args=("average",))
st.write("")

# ───────────────────────── LAYOUT ─────────────────────────
left, right = st.columns([1.2, 1], gap="large")

with left:
    for title, sub, keys in GROUPS:
        with st.container(border=True):
            st.markdown(f'<div class="sec-title">{title}</div><div class="sec-sub">{sub}</div>', unsafe_allow_html=True)
            cols = st.columns(2)
            for i, k in enumerate(keys):
                label, icon, lo, hi, step, _ = FEATURES[k]
                with cols[i % 2]:
                    if k == "scholarship":
                        st.toggle(f"{icon} {label}", key=f"f_{k}")
                    else:
                        fmt = "%.1f" if isinstance(step, float) else "%d"
                        st.slider(f"{icon} {label}", lo, hi, step=step, key=f"f_{k}", format=fmt)

# collect inputs → dataframe in the model's own column order
vals = {k: st.session_state[f"f_{k}"] for k in FEATURES}
vals["scholarship"] = int(vals["scholarship"])
X = pd.DataFrame([vals])[ORDER]
p_risk = float(model.predict_proba(X)[0][1])

if p_risk < 0.30:
    band, color, msg = "LOW RISK", "#2EE6A6", "Signals look healthy. Keep the current rhythm going."
elif p_risk < 0.60:
    band, color, msg = "WATCH ZONE", "#FFC247", "Mixed signals. A few habits could tip this either way."
else:
    band, color, msg = "HIGH RISK", "#FF3D6E", "Several indicators point the wrong way. Early support would help."
label_txt = POSITIVE_LABEL if p_risk >= 0.5 else NEGATIVE_LABEL

# per-feature push vs. the reference (default) student, in log-odds
ref = PRESETS["average"]
contrib = {k: COEF[k] * (float(vals[k]) - float(ref[k])) for k in ORDER}
top_up = [k for k, v in sorted(contrib.items(), key=lambda x: -x[1]) if v > 0.05][:3]
top_down = [k for k, v in sorted(contrib.items(), key=lambda x: x[1]) if v < -0.05][:3]

with right:
    with st.container(border=True):
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p_risk * 100,
            number={"suffix": "%", "font": {"size": 54, "color": color, "family": "Space Grotesk"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#6C68A0", "tickfont": {"color": "#6C68A0", "size": 11}},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "rgba(255,255,255,.04)", "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(46,230,166,.16)"},
                    {"range": [30, 60], "color": "rgba(255,194,71,.16)"},
                    {"range": [60, 100], "color": "rgba(255,61,110,.18)"},
                ],
                "threshold": {"line": {"color": "#fff", "width": 3}, "thickness": .85, "value": p_risk * 100},
            }))
        gauge.update_layout(height=250, margin=dict(l=25, r=25, t=25, b=0), paper_bgcolor="rgba(0,0,0,0)",
                            font={"color": "#EDEBFF"})
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})

        chips = "".join(f'<span class="chip bad">▲ {LABEL[k]}</span>' for k in top_up) + \
                "".join(f'<span class="chip good">▼ {LABEL[k]}</span>' for k in top_down)
        st.markdown(
            f"""
<div class="verdict">
<div class="lbl">MODEL VERDICT · {band}</div>
<div class="big" style="color:{color};text-shadow:0 0 28px {color}88">{label_txt}</div>
<div class="msg">{msg}</div>
<div class="chips">{chips}</div>
</div>
""",
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown('<div class="sec-title">PROFILE SHAPE</div><div class="sec-sub">Each axis normalised to its slider range</div>',
                    unsafe_allow_html=True)
        num_keys = [k for k in ORDER if k != "scholarship"]
        norm = [(float(vals[k]) - FEATURES[k][2]) / (FEATURES[k][3] - FEATURES[k][2]) for k in num_keys]
        refn = [(float(ref[k]) - FEATURES[k][2]) / (FEATURES[k][3] - FEATURES[k][2]) for k in num_keys]
        names = [LABEL[k] for k in num_keys]
        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(r=refn + refn[:1], theta=names + names[:1], name="Reference",
                                        line=dict(color="rgba(255,255,255,.35)", dash="dot")))
        radar.add_trace(go.Scatterpolar(r=norm + norm[:1], theta=names + names[:1], name="This student", fill="toself",
                                        line=dict(color="#8B5CFF", width=3), fillcolor="rgba(139,92,255,.30)"))
        radar.update_layout(
            height=360, margin=dict(l=55, r=55, t=20, b=20), paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#B9B5E6", "size": 10}, showlegend=True,
            legend=dict(orientation="h", y=-0.08, x=.5, xanchor="center"),
            polar=dict(bgcolor="rgba(0,0,0,0)",
                       radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor="rgba(255,255,255,.12)"),
                       angularaxis=dict(gridcolor="rgba(255,255,255,.12)")),
        )
        st.plotly_chart(radar, use_container_width=True, config={"displayModeBar": False})

# ───────────────────────── TABS ─────────────────────────
st.write("")
t1, t2, t3 = st.tabs(["🔍 Why this score", "📦 Batch predict (CSV)", "🧬 About the model"])

with t1:
    with st.container(border=True):
        st.markdown('<div class="sec-title">RISK DRIVERS</div>'
                    '<div class="sec-sub">How far each input pushes the score away from the reference student (log-odds). '
                    'Red raises risk, green lowers it.</div>', unsafe_allow_html=True)
        items = sorted(contrib.items(), key=lambda x: x[1])
        bar = go.Figure(go.Bar(
            x=[v for _, v in items], y=[LABEL[k] for k, _ in items], orientation="h",
            marker=dict(color=["#FF3D6E" if v > 0 else "#2EE6A6" for _, v in items],
                        line=dict(width=0)),
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
        bar.update_layout(height=420, margin=dict(l=10, r=20, t=10, b=30), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font={"color": "#B9B5E6"},
                          xaxis=dict(gridcolor="rgba(255,255,255,.08)", zeroline=True, zerolinecolor="rgba(255,255,255,.4)"),
                          yaxis=dict(gridcolor="rgba(0,0,0,0)"))
        st.plotly_chart(bar, use_container_width=True, config={"displayModeBar": False})

with t2:
    with st.container(border=True):
        st.markdown('<div class="sec-title">BULK SCORING</div>'
                    '<div class="sec-sub">Upload a CSV with these exact columns and score every row at once.</div>',
                    unsafe_allow_html=True)
        tmpl = pd.DataFrame([{k: PRESETS["average"][k] for k in ORDER}]).astype(float)
        tmpl["scholarship"] = tmpl["scholarship"].astype(int)
        st.download_button("⬇ Download CSV template", tmpl.to_csv(index=False).encode(), "template.csv", "text/csv")
        up = st.file_uploader("Drop your CSV here", type="csv", label_visibility="collapsed")
        if up is not None:
            try:
                df = pd.read_csv(up)
                missing = [c for c in ORDER if c not in df.columns]
                if missing:
                    st.error(f"Missing columns: {', '.join(missing)}")
                else:
                    out = df.copy()
                    out["risk_probability"] = model.predict_proba(df[ORDER])[:, 1]
                    out["prediction"] = np.where(out["risk_probability"] >= .5, POSITIVE_LABEL, NEGATIVE_LABEL)
                    st.dataframe(out, use_container_width=True, column_config={
                        "risk_probability": st.column_config.ProgressColumn("risk_probability", min_value=0, max_value=1, format="%.2f")})
                    st.download_button("⬇ Download results", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")
            except Exception as e:  # noqa
                st.error(f"Could not process that file: {e}")

with t3:
    with st.container(border=True):
        st.markdown('<div class="sec-title">MODEL CARD</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Algorithm", "Logistic Regression")
        c2.metric("Input features", len(ORDER))
        c3.metric("Classes", " / ".join(map(str, model.classes_)))
        st.caption(f"Class 1 is shown as **{POSITIVE_LABEL}** and class 0 as **{NEGATIVE_LABEL}**. "
                   "Change `POSITIVE_LABEL` / `NEGATIVE_LABEL` at the top of app.py if your target means something else.")
        coef_df = pd.DataFrame({"feature": ORDER, "coefficient": [COEF[k] for k in ORDER]}).sort_values("coefficient")
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.caption("⚠️ Predictions are statistical estimates for guidance only, not a final judgement about any student.")

st.markdown('<div class="foot">BUILT WITH STREAMLIT · SCIKIT-LEARN · PLOTLY</div>', unsafe_allow_html=True)
