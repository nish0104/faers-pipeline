"""
app.py - FDA Drug Adverse Event Analysis
Clinical white medical research portal UI
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

from pipeline import run_pipeline
from src.analysis.ror_analysis import run_ror_analysis
from src.visualization.network import save_figures

st.set_page_config(
    page_title="FDA Drug Safety Analysis",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Global white background ── */
.stApp { background-color: #f8fafc; color: #1e293b; }
[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}

/* ── Sidebar text ── */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] div { color: #334155 !important; }

/* ── Primary button ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0ea5e9, #0284c7) !important;
    color: #fff !important; font-weight: 600 !important;
    border: none !important; border-radius: 6px !important;
    font-size: 0.8rem !important; letter-spacing: 0.03em;
    padding: 0.5rem 1rem !important;
}
.stButton > button {
    background: #f1f5f9 !important; color: #334155 !important;
    border: 1px solid #e2e8f0 !important; border-radius: 6px !important;
    font-size: 0.8rem !important;
}
.stButton > button:hover {
    background: #e0f2fe !important;
    border-color: #0ea5e9 !important;
    color: #0284c7 !important;
}

/* ── Inputs ── */
.stTextInput input {
    background: #f8fafc !important; color: #1e293b !important;
    border: 1px solid #cbd5e1 !important; border-radius: 6px !important;
}
.stTextInput input:focus { border-color: #0ea5e9 !important; }

/* ── Metric cards ── */
.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.metric-value { font-size: 1.8rem; font-weight: 700; color: #0ea5e9; }
.metric-label { font-size: 0.68rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.3rem; }
.metric-sub { font-size: 0.7rem; color: #cbd5e1; margin-top: 0.2rem; }

/* ── Header ── */
.clinical-header {
    background: #ffffff;
    border-bottom: 3px solid #0ea5e9;
    padding: 1.2rem 2rem;
    margin-bottom: 1.5rem;
    border-radius: 0 0 8px 8px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    display: flex; align-items: center; gap: 1rem;
}
.clinical-logo {
    font-size: 1.3rem; font-weight: 800;
    color: #0ea5e9; letter-spacing: -0.03em;
}
.clinical-subtitle {
    font-size: 0.72rem; color: #94a3b8;
    text-transform: uppercase; letter-spacing: 0.1em;
}
.drug-badge {
    background: #0ea5e9; color: #fff;
    font-weight: 800; padding: 0.3rem 1rem;
    border-radius: 6px; font-size: 1rem;
    letter-spacing: 0.05em;
}

/* ── Section headers ── */
.section-header {
    font-size: 0.68rem; font-weight: 700; color: #94a3b8;
    text-transform: uppercase; letter-spacing: 0.12em;
    border-bottom: 2px solid #f1f5f9;
    padding-bottom: 0.5rem; margin-bottom: 1rem;
}

/* ── Signal pills ── */
.pill-strong { background:#fef2f2; color:#dc2626; border:1px solid #fecaca; padding:0.15rem 0.6rem; border-radius:20px; font-size:0.7rem; font-weight:600; }
.pill-moderate { background:#fff7ed; color:#ea580c; border:1px solid #fed7aa; padding:0.15rem 0.6rem; border-radius:20px; font-size:0.7rem; font-weight:600; }
.pill-weak { background:#fefce8; color:#ca8a04; border:1px solid #fde68a; padding:0.15rem 0.6rem; border-radius:20px; font-size:0.7rem; font-weight:600; }

/* ── Status badges ── */
.badge-ready { background:#f0fdf4; color:#16a34a; border:1px solid #bbf7d0; padding:0.2rem 0.7rem; border-radius:20px; font-size:0.72rem; font-weight:600; }
.badge-not-ready { background:#fff1f2; color:#e11d48; border:1px solid #fecdd3; padding:0.2rem 0.7rem; border-radius:20px; font-size:0.72rem; font-weight:600; }

/* ── Info cards on welcome ── */
.info-card {
    background: #ffffff; border: 1px solid #e2e8f0;
    border-top: 3px solid #0ea5e9;
    border-radius: 8px; padding: 1.2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* ── Drug suggestion cards ── */
.drug-card {
    background: #f0f9ff; border: 1px solid #bae6fd;
    border-radius: 8px; padding: 0.8rem 1rem;
    text-align: center; cursor: pointer;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background: #f8fafc; border-radius: 8px; padding: 0.2rem; }
.stTabs [data-baseweb="tab"] { color: #64748b !important; border-radius: 6px !important; }
.stTabs [aria-selected="true"] { background: #ffffff !important; color: #0ea5e9 !important; font-weight: 600 !important; box-shadow: 0 1px 3px rgba(0,0,0,0.1) !important; }

/* ── Dataframe ── */
.stDataFrame { border: 1px solid #e2e8f0 !important; border-radius: 8px !important; }

/* ── Sidebar logo area ── */
.sidebar-logo { color: #0ea5e9 !important; font-size: 1.3rem !important; font-weight: 800 !important; }
.sidebar-sub { color: #94a3b8 !important; font-size: 0.7rem !important; text-transform: uppercase; letter-spacing: 0.1em; }

hr { border-color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_drug_analyzed(drug: str) -> bool:
    if not drug: return False
    return (Path("data/analysis") / f"{drug.replace(' ','_').lower()}_ror.parquet").exists()

def get_analyzed_drugs() -> list:
    try:
        return sorted([p.stem.replace("_ror","").replace("_"," ").upper()
                       for p in Path("data/analysis").glob("*_ror.parquet")])
    except: return []

def load_ror(drug: str) -> pd.DataFrame:
    return pd.read_parquet(f"data/analysis/{drug.replace(' ','_').lower()}_ror.parquet")

def load_cleaned(drug: str) -> pd.DataFrame:
    return pd.read_parquet(f"data/cleaned/{drug.replace(' ','_').lower()}_cleaned.parquet")


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in [("active_drug", None), ("ror_df", None), ("cleaned_df", None)]:
    if k not in st.session_state: st.session_state[k] = v


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🔬 FAERS Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">FDA Drug Safety Intelligence</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Drug Query</div>', unsafe_allow_html=True)
    drug_input  = st.text_input("", placeholder="e.g. aspirin, ibuprofen", label_visibility="collapsed").strip()
    num_reports = st.slider("Reports to fetch", 500, 5000, 1000, step=500)
    st.markdown("<br>", unsafe_allow_html=True)

    already = is_drug_analyzed(drug_input)
    if drug_input:
        if already:
            st.markdown('<span class="badge-ready">● Ready to view</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-not-ready">○ Not yet analyzed</span>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    if st.button("⟳ Fetch & Analyze", use_container_width=True, type="primary"):
        if not drug_input:
            st.error("Please enter a drug name!")
        else:
            with st.status(f"Analyzing {drug_input.upper()}...", expanded=True) as status:
                try:
                    st.write("📥 Fetching from FDA FAERS API...")
                    run_pipeline(drug_name=drug_input, limit=num_reports)
                    st.write("📊 Running ROR analysis...")
                    run_ror_analysis(drug_input)
                    st.write("🕸️ Building network graphs...")
                    save_figures(drug_input)
                    status.update(label=f"✅ Done!", state="complete")
                    st.session_state.active_drug  = drug_input.upper()
                    st.session_state.ror_df       = load_ror(drug_input)
                    st.session_state.cleaned_df   = load_cleaned(drug_input)
                    st.rerun()
                except Exception as e:
                    status.update(label="❌ Error", state="error")
                    st.error(str(e))

    st.divider()
    analyzed = get_analyzed_drugs()
    if analyzed:
        st.markdown('<div class="section-header">Analyzed Drugs</div>', unsafe_allow_html=True)
        for d in analyzed:
            label = f"▶  {d}" if d == st.session_state.active_drug else d
            if st.button(label, key=f"btn_{d}", use_container_width=True):
                st.session_state.active_drug  = d
                st.session_state.ror_df       = load_ror(d)
                st.session_state.cleaned_df   = load_cleaned(d)
                st.rerun()

    st.divider()
    st.caption("Data: FDA FAERS API  ·  Method: Reporting Odds Ratio (ROR)")


# ── Main ──────────────────────────────────────────────────────────────────────
active = st.session_state.active_drug
ror_df = st.session_state.ror_df
cln_df = st.session_state.cleaned_df

if not active:
    st.markdown("""
    <div class="clinical-header">
        <div style="background:#0ea5e9;color:#fff;padding:0.5rem 1rem;border-radius:8px;font-size:1.5rem">💊</div>
        <div>
            <div class="clinical-logo">FDA Adverse Event Signal Detection</div>
            <div class="clinical-subtitle">Pharmacovigilance · Reporting Odds Ratio · Drug Interaction Networks</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col, icon, title, color, desc in [
        (c1, "📥", "Data Ingestion", "#0ea5e9", "Fetch millions of real adverse event reports directly from the FDA FAERS public API — no API key, no cost"),
        (c2, "📊", "Signal Detection", "#8b5cf6", "Apply Reporting Odds Ratio (ROR) — the gold standard pharmacovigilance method used by FDA and EMA analysts"),
        (c3, "🕸️", "Network Analysis", "#10b981", "Visualize drug-reaction signals and drug co-occurrence patterns as interactive network graphs"),
    ]:
        with col:
            st.markdown(f"""
            <div class="info-card" style="border-top-color:{color}">
                <div style="font-size:1.8rem;margin-bottom:0.5rem">{icon}</div>
                <div style="font-size:0.75rem;font-weight:700;color:{color};text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem">{title}</div>
                <div style="font-size:0.82rem;color:#64748b;line-height:1.6">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#f0f9ff;border:1px solid #bae6fd;border-radius:8px;padding:1rem 1.5rem;margin-bottom:1rem">
        <div style="font-size:0.7rem;font-weight:700;color:#0284c7;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.8rem">What is ROR?</div>
        <div style="font-size:0.85rem;color:#334155;line-height:1.7">
        The <b>Reporting Odds Ratio (ROR)</b> measures how much more often a drug-reaction pair is reported
        compared to what would be expected by chance. An ROR > 1 with a lower 95% confidence interval > 1
        indicates a statistically significant safety signal — the same criteria used by the FDA, EMA, and
        pharmaceutical companies worldwide.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Try These Examples</div>', unsafe_allow_html=True)
    dc1, dc2, dc3, dc4 = st.columns(4)
    for col, drug, category, desc in [
        (dc1, "ASPIRIN", "Analgesic", "Common painkiller & blood thinner"),
        (dc2, "IBUPROFEN", "NSAID", "Anti-inflammatory pain relief"),
        (dc3, "METFORMIN", "Antidiabetic", "Type 2 diabetes management"),
        (dc4, "LISINOPRIL", "ACE Inhibitor", "Blood pressure medication"),
    ]:
        with col:
            st.markdown(f"""
            <div class="drug-card">
                <div style="font-size:0.95rem;font-weight:700;color:#0284c7">{drug}</div>
                <div style="font-size:0.65rem;color:#0ea5e9;font-weight:600;margin:0.2rem 0">{category}</div>
                <div style="font-size:0.72rem;color:#64748b">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

else:
    signals   = ror_df[ror_df["is_signal"]] if ror_df is not None else pd.DataFrame()
    n_reports = cln_df["report_id"].nunique() if cln_df is not None else 0
    n_rx      = ror_df["reaction"].nunique()  if ror_df is not None else 0
    n_sig     = len(signals)
    n_drugs   = cln_df["drug"].nunique()      if cln_df is not None else 0

    st.markdown(f"""
    <div class="clinical-header">
        <span class="drug-badge">{active}</span>
        <div>
            <div class="clinical-logo" style="font-size:1.1rem">Adverse Event Profile</div>
            <div class="clinical-subtitle">FDA FAERS · Reporting Odds Ratio · {n_reports:,} reports analyzed</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    for col, label, val, sub in [
        (m1, "Reports Analyzed",  f"{n_reports:,}",  "FDA FAERS records"),
        (m2, "Reactions Found",   f"{n_rx:,}",        "Unique adverse events"),
        (m3, "Signals Detected",  str(n_sig),          "ROR lower CI > 1"),
        (m4, "Co-medications",    f"{n_drugs:,}",     "Drugs taken together"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2, tab3, tab4 = st.tabs(["📊 ROR Signals", "🕸️ Networks", "📈 Trends", "🔬 Raw Data"])

    with tab1:
        st.markdown('<div class="section-header">Pharmacovigilance Signal Report</div>', unsafe_allow_html=True)
        if signals.empty:
            st.info("No statistically significant signals found. Try fetching more reports.")
        else:
            col_f, col_i = st.columns([2, 3])
            with col_f:
                strengths = ["All"] + [s for s in ["Very Strong","Strong","Moderate","Weak"] if s in signals["signal_strength"].values]
                selected  = st.selectbox("Filter by signal strength", strengths)
            filtered = signals if selected == "All" else signals[signals["signal_strength"] == selected]
            top20    = filtered.nlargest(20, "ROR")
            colors   = {"Weak":"#fbbf24","Moderate":"#f97316","Strong":"#ef4444","Very Strong":"#7c3aed"}

            fig = go.Figure(go.Bar(
                x=top20["ROR"], y=top20["reaction"], orientation="h",
                marker_color=[colors.get(str(s), "#94a3b8") for s in top20["signal_strength"]],
                error_x=dict(type="data",
                    array=top20["ROR_upper_95CI"]-top20["ROR"],
                    arrayminus=top20["ROR"]-top20["ROR_lower_95CI"],
                    color="#cbd5e1"),
                hovertemplate="<b>%{y}</b><br>ROR: %{x:.2f}<extra></extra>",
            ))
            fig.add_vline(x=1, line_dash="dash", line_color="#cbd5e1",
                          annotation_text="Baseline (ROR=1)", annotation_font_color="#94a3b8")
            fig.update_layout(
                paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
                font=dict(color="#1e293b", size=12),
                height=420,
                xaxis=dict(
                    title="Reporting Odds Ratio (ROR)",
                    gridcolor="#e2e8f0",
                    tickfont=dict(color="#1e293b", size=11),
                ),
                yaxis=dict(
                    autorange="reversed",
                    gridcolor="#e2e8f0",
                    tickfont=dict(color="#1e293b", size=11),
                ),
                margin=dict(l=10, r=20, t=20, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

            display = filtered[["reaction","A","ROR","ROR_lower_95CI","ROR_upper_95CI","signal_strength"]].rename(columns={
                "reaction":"Adverse Reaction","A":"Cases (n)",
                "ROR_lower_95CI":"Lower 95% CI","ROR_upper_95CI":"Upper 95% CI",
                "signal_strength":"Signal Strength"}).round(2)
            st.dataframe(display, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown('<div class="section-header">Interactive Network Visualization</div>', unsafe_allow_html=True)
        st.markdown("""
        <style>
        [data-testid="stRadio"] label { color: #1e293b !important; font-size: 0.85rem !important; }
        [data-testid="stRadio"] div { color: #1e293b !important; }
        </style>
        """, unsafe_allow_html=True)
        net_type = st.radio("", ["Reaction Signal Network","Drug Co-occurrence Network"], horizontal=True)
        safe     = active.replace(" ","_").lower()
        path     = Path(f"data/analysis/{safe}_{'reaction' if 'Reaction' in net_type else 'codrug'}_network.html")
        if path.exists():
            st.components.v1.html(open(path, encoding="utf-8").read(), height=580)
        else:
            st.info("Network not generated yet.")

    with tab3:
        st.markdown('<div class="section-header">Reporting Trends</div>', unsafe_allow_html=True)
        if cln_df is not None:
            yearly = (cln_df[cln_df["query_drug"]==active]
                .drop_duplicates("report_id")["year"]
                .value_counts().sort_index().reset_index())
            yearly.columns = ["Year","Reports"]
            yearly = yearly[yearly["Year"] != "Unknown"]
            fig_t = px.area(yearly, x="Year", y="Reports",
                title=f"{active} — Adverse Event Reports by Year",
                color_discrete_sequence=["#0ea5e9"])
            fig_t.update_layout(
                paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
                font=dict(color="#1e293b", size=11), height=300,
                xaxis=dict(tickfont=dict(color="#1e293b"), title_font=dict(color="#1e293b"), gridcolor="#e2e8f0"),
                yaxis=dict(tickfont=dict(color="#1e293b"), title_font=dict(color="#1e293b"), gridcolor="#e2e8f0"),
                title_font=dict(color="#1e293b"),
                margin=dict(l=10,r=10,t=50,b=30))
            fig_t.update_traces(fillcolor="rgba(14,165,233,0.1)", line_color="#0ea5e9")
            st.plotly_chart(fig_t, use_container_width=True)

            ca, cb = st.columns(2)
            with ca:
                st.markdown('<div class="section-header">Top 10 Reactions</div>', unsafe_allow_html=True)
                top_rx = cln_df["reaction"].value_counts().head(10).reset_index()
                top_rx.columns = ["Reaction","Count"]
                fig_r = px.bar(top_rx, x="Count", y="Reaction", orientation="h",
                    color_discrete_sequence=["#0ea5e9"])
                fig_r.update_layout(
                    paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
                    font=dict(color="#1e293b", size=11), height=370,
                    xaxis=dict(tickfont=dict(color="#1e293b", size=11), gridcolor="#e2e8f0"),
                    yaxis=dict(
                        tickfont=dict(color="#1e293b", size=11),
                        autorange="reversed",
                        gridcolor="#e2e8f0",
                        tickmode="array",
                        tickvals=top_rx["Reaction"].tolist(),
                        ticktext=top_rx["Reaction"].tolist(),
                    ),
                    margin=dict(l=180, r=10, t=10, b=20))
                st.plotly_chart(fig_r, use_container_width=True)
            with cb:
                st.markdown('<div class="section-header">Seriousness Breakdown</div>', unsafe_allow_html=True)
                ser = cln_df.drop_duplicates("report_id")["seriousness"].value_counts().reset_index()
                ser.columns = ["Type","Count"]
                fig_s = px.pie(ser, values="Count", names="Type",
                    color_discrete_sequence=["#0ea5e9","#38bdf8","#7dd3fc","#bae6fd","#e0f2fe","#93c5fd"])
                fig_s.update_layout(
                    paper_bgcolor="#ffffff",
                    font=dict(color="#1e293b", size=11),
                    legend=dict(font=dict(color="#1e293b")),
                    height=320, margin=dict(l=10,r=10,t=10,b=10))
                fig_s.update_traces(textfont=dict(color="#1e293b"))
                st.plotly_chart(fig_s, use_container_width=True)

    with tab4:
        st.markdown('<div class="section-header">Drug-Reaction Pair Data</div>', unsafe_allow_html=True)
        if cln_df is not None:
            st.dataframe(
                cln_df[["report_id","drug","reaction","seriousness","year","sex","country"]].head(500),
                use_container_width=True, hide_index=True)
            st.caption(f"Showing first 500 of {len(cln_df):,} rows")
