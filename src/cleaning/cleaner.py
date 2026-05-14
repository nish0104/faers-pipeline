"""
src/cleaning/cleaner.py
------------------------
Cleans raw FDA FAERS adverse event reports into structured
drug-reaction pairs ready for analysis.

Each raw report contains:
  - Multiple drugs the patient was taking
  - Multiple adverse reactions that occurred
  - Seriousness indicators (death, hospitalization, etc.)
  - Patient demographics (age, sex, country)

We explode these into flat drug-reaction pair rows.
"""

import json
import pandas as pd
from pathlib import Path
from loguru import logger

CLEANED_DIR = Path("data/cleaned")

# ── Seriousness Mapping ───────────────────────────────────────────────────────

SERIOUS_LABELS = {
    "1": "Death",
    "2": "Life-Threatening",
    "3": "Hospitalization",
    "4": "Disability",
    "5": "Congenital Anomaly",
    "6": "Other Serious",
}


# ── Extract Drug Names from Report ───────────────────────────────────────────

def extract_drugs(report: dict) -> list[str]:
    """Extract all drug names from a single adverse event report."""
    drugs = []
    patient = report.get("patient", {})
    for drug in patient.get("drug", []):
        name = drug.get("medicinalproduct", "").strip().upper()
        if name and len(name) > 1:
            drugs.append(name)
    return list(set(drugs))  # deduplicate


# ── Extract Reactions from Report ─────────────────────────────────────────────

def extract_reactions(report: dict) -> list[str]:
    """Extract all adverse reaction terms from a single report."""
    reactions = []
    patient = report.get("patient", {})
    for reaction in patient.get("reaction", []):
        term = reaction.get("reactionmeddrapt", "").strip().title()
        if term:
            reactions.append(term)
    return list(set(reactions))


# ── Extract Seriousness ───────────────────────────────────────────────────────

def extract_seriousness(report: dict) -> str:
    """Extract the most severe seriousness label from a report."""
    for key, label in SERIOUS_LABELS.items():
        if report.get(f"serious{label.lower().replace('-','').replace(' ','')}") == "1":
            return label
    if report.get("serious") == "1":
        return "Serious (unspecified)"
    return "Non-serious"


# ── Extract Patient Info ──────────────────────────────────────────────────────

def extract_patient_info(report: dict) -> dict:
    """Extract patient demographics."""
    patient = report.get("patient", {})
    age = patient.get("patientonsetage", None)
    sex_code = patient.get("patientsex", "0")
    sex = {"1": "Male", "2": "Female"}.get(sex_code, "Unknown")
    country = report.get("occurcountry", "Unknown")
    return {"age": age, "sex": sex, "country": country}


# ── Main Cleaner ──────────────────────────────────────────────────────────────

def clean_reports(raw_reports: list[dict], drug_name: str) -> pd.DataFrame:
    """
    Convert raw FAERS reports into a clean flat DataFrame.

    Each row = one drug-reaction pair from one report.

    Columns:
        report_id, drug, reaction, seriousness, age, sex, country, year
    """
    rows = []

    for report in raw_reports:
        report_id   = report.get("safetyreportid", "unknown")
        drugs       = extract_drugs(report)
        reactions   = extract_reactions(report)
        seriousness = extract_seriousness(report)
        patient     = extract_patient_info(report)

        # Get report year
        date_str = report.get("receiptdate", report.get("receivedate", ""))
        year = date_str[:4] if date_str else "Unknown"

        # Create one row per drug-reaction combination
        for drug in drugs:
            for reaction in reactions:
                rows.append({
                    "report_id":   report_id,
                    "query_drug":  drug_name.upper(),
                    "drug":        drug,
                    "reaction":    reaction,
                    "seriousness": seriousness,
                    "age":         patient["age"],
                    "sex":         patient["sex"],
                    "country":     patient["country"],
                    "year":        year,
                })

    df = pd.DataFrame(rows)
    logger.info(f"Created {len(df):,} drug-reaction pair rows from {len(raw_reports):,} reports")
    return df


# ── Save Cleaned Data ─────────────────────────────────────────────────────────

def save_cleaned(df: pd.DataFrame, drug_name: str) -> Path:
    """Save cleaned DataFrame to Parquet."""
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = drug_name.replace(" ", "_").lower()
    out_path  = CLEANED_DIR / f"{safe_name}_cleaned.parquet"
    df.to_parquet(out_path, index=False)
    logger.success(f"Saved cleaned data: {out_path} ({len(df):,} rows)")
    return out_path


# ── Load and Clean Pipeline ───────────────────────────────────────────────────

def load_and_clean(drug_name: str) -> pd.DataFrame:
    """Load raw JSON and clean it."""
    safe_name = drug_name.replace(" ", "_").lower()
    raw_path  = Path("data/raw") / f"{safe_name}_events.json"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"No raw data for '{drug_name}'. "
            f"Run ingestion first: python -m src.ingestion.faers_fetcher --drug {drug_name}"
        )

    with open(raw_path) as f:
        raw_reports = json.load(f)

    logger.info(f"Loaded {len(raw_reports):,} raw reports for {drug_name}")
    df = clean_reports(raw_reports, drug_name)
    save_cleaned(df, drug_name)
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Clean raw FAERS data")
    parser.add_argument("--drug", required=True, help="Drug name")
    args = parser.parse_args()

    df = load_and_clean(args.drug)
    print(f"\nCleaned data shape: {df.shape}")
    print(df.head())
    print(f"\nTop reactions:\n{df['reaction'].value_counts().head(10)}")
    print(f"\nTop co-drugs:\n{df['drug'].value_counts().head(10)}")
