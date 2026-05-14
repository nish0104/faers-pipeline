"""
src/visualization/network.py
------------------------------
Phase 4: Build drug-reaction network graphs using NetworkX and Plotly.

Two types of graphs:
1. Drug-Reaction network — drug node connected to its significant reactions
2. Drug-Drug co-occurrence — drugs connected if they appear together in reports

Usage:
    python -m src.visualization.network --drug aspirin
"""

import json
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
from pathlib import Path
from loguru import logger

ANALYSIS_DIR = Path("data/analysis")
CLEANED_DIR  = Path("data/cleaned")


# ── Load ROR Signals ──────────────────────────────────────────────────────────

def load_signals(drug_name: str) -> pd.DataFrame:
    """Load ROR signals for a drug."""
    safe_name = drug_name.replace(" ", "_").lower()
    path      = ANALYSIS_DIR / f"{safe_name}_ror.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"No ROR data for '{drug_name}'. "
            f"Run: python -m src.analysis.ror_analysis --drug {drug_name}"
        )
    df = pd.read_parquet(path)
    return df[df["is_signal"]].copy()


# ── Build Drug-Reaction Network ───────────────────────────────────────────────

def build_drug_reaction_network(drug_name: str, top_n: int = 30) -> nx.Graph:
    """
    Build a bipartite network:
      - Drug node in the center
      - Reaction nodes around it
      - Edge weight = ROR value
    """
    signals = load_signals(drug_name)

    if signals.empty:
        logger.warning(f"No signals found for {drug_name}")
        return nx.Graph()

    # Take top N reactions by ROR
    top_signals = signals.nlargest(top_n, "ROR")

    G = nx.Graph()

    # Add drug node
    drug_upper = drug_name.upper()
    G.add_node(drug_upper, node_type="drug", size=30, color="#00a8ff")

    # Add reaction nodes and edges
    for _, row in top_signals.iterrows():
        reaction = row["reaction"]
        ror      = row["ROR"]
        n_cases  = row["A"]
        strength = str(row["signal_strength"])

        # Color by signal strength
        color = {
            "Weak":        "#fbbf24",
            "Moderate":    "#f97316",
            "Strong":      "#ef4444",
            "Very Strong": "#7c3aed",
        }.get(strength, "#94a3b8")

        G.add_node(
            reaction,
            node_type="reaction",
            size=max(10, min(25, n_cases / 5)),
            color=color,
            ror=ror,
            n_cases=n_cases,
            strength=strength,
        )
        G.add_edge(
            drug_upper, reaction,
            weight=ror,
            n_cases=n_cases,
            strength=strength,
        )

    logger.info(f"Built drug-reaction network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ── Build Drug Co-occurrence Network ──────────────────────────────────────────

def build_codrug_network(drug_name: str, top_n: int = 20) -> nx.Graph:
    """
    Build a network of drugs that frequently co-occur with the query drug
    in serious adverse event reports.
    """
    safe_name = drug_name.replace(" ", "_").lower()
    path      = CLEANED_DIR / f"{safe_name}_cleaned.parquet"
    df        = pd.read_parquet(path)

    drug_upper = drug_name.upper()

    # Get reports containing the query drug
    drug_report_ids = set(df[df["drug"] == drug_upper]["report_id"])

    # Find co-occurring drugs in those reports
    co_drugs = (
        df[
            (df["report_id"].isin(drug_report_ids)) &
            (df["drug"] != drug_upper)
        ]["drug"]
        .value_counts()
        .head(top_n)
    )

    G = nx.Graph()
    G.add_node(drug_upper, node_type="query_drug", size=35, color="#00a8ff")

    for co_drug, count in co_drugs.items():
        G.add_node(co_drug, node_type="co_drug", size=max(8, count/10), color="#34d399")
        G.add_edge(drug_upper, co_drug, weight=count, co_occurrences=count)

    logger.info(f"Built co-drug network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ── Plot Network with Plotly ──────────────────────────────────────────────────

def plot_network(G: nx.Graph, title: str, drug_name: str) -> go.Figure:
    """
    Create an interactive Plotly network visualization.
    """
    if G.number_of_nodes() == 0:
        logger.warning("Empty graph — nothing to plot")
        return go.Figure()

    # Use spring layout for node positions
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

    # ── Edge traces ───────────────────────────────────────────────────────
    edge_traces = []
    max_weight  = max((d.get("weight", 1) for _, _, d in G.edges(data=True)), default=1)

    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        weight  = data.get("weight", 1)
        opacity = 0.3 + 0.6 * (weight / max_weight)
        width   = 1 + 4 * (weight / max_weight)

        # Color edges by strength
        strength = data.get("strength", "")
        edge_color = {
            "Weak":        "rgba(251,191,36,",
            "Moderate":    "rgba(249,115,22,",
            "Strong":      "rgba(239,68,68,",
            "Very Strong": "rgba(124,58,237,",
        }.get(str(strength), "rgba(148,163,184,")
        edge_color += f"{opacity})"

        edge_traces.append(go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode="lines",
            line=dict(width=width, color=edge_color),
            hoverinfo="none",
            showlegend=False,
        ))

    # ── Node trace ────────────────────────────────────────────────────────
    node_x, node_y = [], []
    node_text      = []
    node_hover     = []
    node_colors    = []
    node_sizes     = []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        data       = G.nodes[node]
        color      = data.get("color", "#94a3b8")
        size       = data.get("size", 15)
        node_type  = data.get("node_type", "")

        node_colors.append(color)
        node_sizes.append(size * 3)
        node_text.append(node if len(node) < 20 else node[:17] + "...")

        if node_type == "drug" or node_type == "query_drug":
            hover = f"<b>{node}</b><br>Query Drug"
        elif node_type == "reaction":
            ror     = data.get("ror", 0)
            n_cases = data.get("n_cases", 0)
            strength = data.get("strength", "")
            hover = (
                f"<b>{node}</b><br>"
                f"ROR: {ror:.2f}<br>"
                f"Cases: {n_cases}<br>"
                f"Signal: {strength}"
            )
        else:
            co_occ = G.edges[drug_name.upper(), node].get("co_occurrences", 0) if G.has_edge(drug_name.upper(), node) else 0
            hover = f"<b>{node}</b><br>Co-occurrences: {co_occ}"

        node_hover.append(hover)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        hoverinfo="text",
        hovertext=node_hover,
        text=node_text,
        textposition="top center",
        textfont=dict(size=9, color="#e0e4ef"),
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=1, color="#1e2535"),
        ),
        showlegend=False,
    )

    # ── Layout ────────────────────────────────────────────────────────────
    fig = go.Figure(
        data=edge_traces + [node_trace],
        layout=go.Layout(
            title=dict(
                text=title,
                font=dict(size=16, color="#e0e4ef"),
                x=0.5,
            ),
            paper_bgcolor="#0a0e1a",
            plot_bgcolor="#0a0e1a",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=20, r=20, t=60, b=20),
            hovermode="closest",
            font=dict(color="#e0e4ef"),
        )
    )

    return fig


# ── Save Figures ──────────────────────────────────────────────────────────────

def save_figures(drug_name: str):
    """Build and save both network graphs as HTML files."""
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name  = drug_name.replace(" ", "_").lower()
    drug_upper = drug_name.upper()

    # Drug-Reaction network
    logger.info("Building drug-reaction signal network...")
    G_dr  = build_drug_reaction_network(drug_name, top_n=25)
    fig_dr = plot_network(
        G_dr,
        title=f"{drug_upper} — Adverse Event Signal Network",
        drug_name=drug_name,
    )
    dr_path = ANALYSIS_DIR / f"{safe_name}_reaction_network.html"
    fig_dr.write_html(str(dr_path))
    logger.success(f"Saved reaction network: {dr_path}")

    # Co-drug network
    logger.info("Building co-drug occurrence network...")
    G_cd   = build_codrug_network(drug_name, top_n=20)
    fig_cd = plot_network(
        G_cd,
        title=f"{drug_upper} — Drug Co-occurrence Network",
        drug_name=drug_name,
    )
    cd_path = ANALYSIS_DIR / f"{safe_name}_codrug_network.html"
    fig_cd.write_html(str(cd_path))
    logger.success(f"Saved co-drug network: {cd_path}")

    return fig_dr, fig_cd


# ── Main ──────────────────────────────────────────────────────────────────────

def run_network(drug_name: str):
    """Full Phase 4 pipeline."""
    logger.info(f"Building network graphs for {drug_name.upper()}...")
    fig_dr, fig_cd = save_figures(drug_name)
    logger.success("Phase 4 complete!")
    logger.info("Open these files in your browser to see the interactive graphs:")
    logger.info(f"  data/analysis/{drug_name.lower()}_reaction_network.html")
    logger.info(f"  data/analysis/{drug_name.lower()}_codrug_network.html")
    logger.info("Next step → build Streamlit dashboard:")
    logger.info("  streamlit run app.py")
    return fig_dr, fig_cd


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build drug interaction network graphs")
    parser.add_argument("--drug", required=True, help="Drug name e.g. aspirin")
    args = parser.parse_args()
    run_network(args.drug)
