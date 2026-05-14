"""
src/analysis/ror_analysis.py
-----------------------------
Phase 3: Disproportionality Analysis using Reporting Odds Ratio (ROR).

ROR is the standard method used by the FDA, EMA, and pharmaceutical
companies to detect drug-adverse event signals from spontaneous reports.

Formula:
    ROR = (A * D) / (B * C)

    Where for a given drug-reaction pair:
        A = reports WITH drug AND reaction
        B = reports WITH drug but WITHOUT reaction
        C = reports WITHOUT drug but WITH reaction
        D = reports WITHOUT drug AND WITHOUT reaction

A signal is flagged when:
    - ROR > 1 (reaction appears more than expected)
    - Lower 95% CI > 1 (statistically significant)
    - A >= 3 (minimum case threshold)

Usage:
    python -m src.analysis.ror_analysis --drug aspirin
"""

import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from scipy import stats

ANALYSIS_DIR = Path("data/analysis")
CLEANED_DIR  = Path("data/cleaned")

# ── Load Cleaned Data ─────────────────────────────────────────────────────────

def load_cleaned(drug_name: str) -> pd.DataFrame:
    """Load cleaned parquet file for a drug."""
    safe_name = drug_name.replace(" ", "_").lower()
    path      = CLEANED_DIR / f"{safe_name}_cleaned.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"No cleaned data for '{drug_name}'. "
            f"Run pipeline.py first: python pipeline.py --drug {drug_name}"
        )
    df = pd.read_parquet(path)
    logger.info(f"Loaded {len(df):,} rows for {drug_name}")
    return df


# ── Build Contingency Counts ──────────────────────────────────────────────────

def build_contingency(df: pd.DataFrame, drug_name: str) -> pd.DataFrame:
    """
    Build A, B, C, D counts for every reaction associated with the drug.

    Total reports N = unique report_ids in the dataset
    For each reaction:
        A = reports with DRUG and REACTION
        B = reports with DRUG but not REACTION
        C = reports with REACTION but not DRUG
        D = reports with neither
    """
    drug_upper = drug_name.upper()

    # Total unique reports in dataset
    N = df["report_id"].nunique()
    logger.info(f"Total unique reports: {N:,}")

    # Reports containing the query drug
    drug_reports = set(
        df[df["drug"] == drug_upper]["report_id"].unique()
    )
    n_drug = len(drug_reports)
    logger.info(f"Reports containing {drug_upper}: {n_drug:,}")

    # For each reaction, compute A, B, C, D
    records = []

    # Get all reactions associated with the query drug
    drug_reaction_df = df[df["drug"] == drug_upper]
    reactions = drug_reaction_df["reaction"].value_counts()

    logger.info(f"Computing ROR for {len(reactions):,} reactions...")

    for reaction, a in reactions.items():
        # A: reports with both drug AND reaction
        # (already = count of reaction in drug_reaction_df)

        # Reports containing this reaction (from any drug)
        reaction_reports = set(df[df["reaction"] == reaction]["report_id"].unique())
        n_reaction = len(reaction_reports)

        # B: reports with drug but NOT this reaction
        b = n_drug - a

        # C: reports with reaction but NOT this drug
        c = n_reaction - a

        # D: reports with neither
        d = N - a - b - c

        # Skip if any cell is zero or negative
        if b <= 0 or c <= 0 or d <= 0 or a < 3:
            continue

        records.append({
            "drug":        drug_upper,
            "reaction":    reaction,
            "A":           a,   # drug + reaction
            "B":           b,   # drug only
            "C":           c,   # reaction only
            "D":           d,   # neither
            "n_drug":      n_drug,
            "n_reaction":  n_reaction,
            "N":           N,
        })

    df_counts = pd.DataFrame(records)
    logger.info(f"Built contingency table: {len(df_counts):,} drug-reaction pairs")
    return df_counts


# ── Calculate ROR ─────────────────────────────────────────────────────────────

def calculate_ror(df_counts: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate ROR and 95% confidence interval for each drug-reaction pair.

    ROR     = (A * D) / (B * C)
    SE(lnROR) = sqrt(1/A + 1/B + 1/C + 1/D)
    CI_lower  = exp(ln(ROR) - 1.96 * SE)
    CI_upper  = exp(ln(ROR) + 1.96 * SE)

    Signal = ROR_lower_95CI > 1 AND A >= 3
    """
    df = df_counts.copy()

    # ROR calculation
    df["ROR"] = (df["A"] * df["D"]) / (df["B"] * df["C"])

    # Standard error of log(ROR)
    df["SE_log_ROR"] = np.sqrt(
        1/df["A"] + 1/df["B"] + 1/df["C"] + 1/df["D"]
    )

    # 95% Confidence Interval
    df["ROR_lower_95CI"] = np.exp(np.log(df["ROR"]) - 1.96 * df["SE_log_ROR"])
    df["ROR_upper_95CI"] = np.exp(np.log(df["ROR"]) + 1.96 * df["SE_log_ROR"])

    # Signal flag — standard pharmacovigilance criteria
    df["is_signal"] = (df["ROR_lower_95CI"] > 1) & (df["A"] >= 3)

    # Signal strength category
    df["signal_strength"] = pd.cut(
        df["ROR"],
        bins=[0, 1, 2, 5, 10, float("inf")],
        labels=["No Signal", "Weak", "Moderate", "Strong", "Very Strong"],
    )

    # Sort by ROR descending
    df = df.sort_values("ROR", ascending=False)

    logger.success(f"ROR calculated for {len(df):,} pairs")
    logger.info(f"Signals detected: {df['is_signal'].sum():,}")
    logger.info(f"Top signal: {df.iloc[0]['reaction']} (ROR={df.iloc[0]['ROR']:.2f})")

    return df


# ── Save Results ──────────────────────────────────────────────────────────────

def save_results(df: pd.DataFrame, drug_name: str) -> Path:
    """Save ROR results to Parquet and CSV."""
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = drug_name.replace(" ", "_").lower()

    # Save full results
    parquet_path = ANALYSIS_DIR / f"{safe_name}_ror.parquet"
    df.to_parquet(parquet_path, index=False)

    # Save signals only as CSV (easy to inspect)
    signals = df[df["is_signal"]].copy()
    csv_path = ANALYSIS_DIR / f"{safe_name}_signals.csv"
    signals.to_csv(csv_path, index=False)

    logger.success(f"Saved ROR results: {parquet_path}")
    logger.success(f"Saved signals CSV: {csv_path} ({len(signals)} signals)")
    return parquet_path


# ── Summary Report ────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, drug_name: str):
    """Print a summary of the ROR analysis."""
    signals = df[df["is_signal"]]

    print(f"\n{'='*60}")
    print(f"ROR SIGNAL SUMMARY FOR: {drug_name.upper()}")
    print(f"{'='*60}")
    print(f"Total drug-reaction pairs analyzed : {len(df):,}")
    print(f"Signals detected (ROR lower CI > 1): {len(signals):,}")
    print(f"\nTop 10 Strongest Signals:")
    print(f"{'-'*60}")

    top10 = signals.nlargest(10, "ROR")[
        ["reaction", "A", "ROR", "ROR_lower_95CI", "ROR_upper_95CI", "signal_strength"]
    ]
    for _, row in top10.iterrows():
        print(
            f"  {row['reaction']:<35} "
            f"n={int(row['A']):>4} | "
            f"ROR={row['ROR']:>7.2f} "
            f"[{row['ROR_lower_95CI']:.2f}-{row['ROR_upper_95CI']:.2f}] "
            f"({row['signal_strength']})"
        )
    print(f"{'='*60}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_ror_analysis(drug_name: str) -> pd.DataFrame:
    """Full Phase 3 pipeline: load → contingency → ROR → save."""
    logger.info(f"{'='*50}")
    logger.info(f"Starting ROR Analysis for {drug_name.upper()}")
    logger.info(f"{'='*50}")

    df          = load_cleaned(drug_name)
    df_counts   = build_contingency(df, drug_name)
    df_ror      = calculate_ror(df_counts)
    save_results(df_ror, drug_name)
    print_summary(df_ror, drug_name)

    logger.success(f"Phase 3 complete for {drug_name.upper()}!")
    logger.info("Next step → build network graph:")
    logger.info(f"  python -m src.visualization.network --drug {drug_name}")

    return df_ror


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ROR Disproportionality Analysis")
    parser.add_argument("--drug", required=True, help="Drug name e.g. aspirin")
    args = parser.parse_args()
    run_ror_analysis(args.drug)
