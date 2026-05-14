"""
pipeline.py
-----------
Master orchestrator for the FAERS Drug Adverse Event Pipeline.

Usage:
    python pipeline.py --drug aspirin --limit 1000
"""

import argparse
from pathlib import Path
from loguru import logger

from src.ingestion.faers_fetcher import fetch_drug_events, save_raw
from src.cleaning.cleaner import load_and_clean

logger.add("logs/pipeline.log", rotation="10 MB", level="DEBUG")


def run_pipeline(drug_name: str, limit: int = 1000, serious_only: bool = True):
    """Run Phase 1 + Phase 2 of the pipeline."""
    logger.info(f"{'='*50}")
    logger.info(f"Starting FAERS pipeline for: {drug_name.upper()}")
    logger.info(f"{'='*50}")

    # Phase 1: Fetch
    logger.info("PHASE 1: Fetching from FDA FAERS API...")
    results = fetch_drug_events(
        drug_name=drug_name,
        limit=limit,
        serious_only=serious_only,
    )

    if not results:
        logger.error(f"No data found for '{drug_name}'")
        return None

    save_raw(drug_name, results)

    # Phase 2: Clean
    logger.info("PHASE 2: Cleaning and structuring data...")
    df = load_and_clean(drug_name)

    # Summary
    logger.info(f"{'='*50}")
    logger.success(f"Pipeline complete for {drug_name.upper()}!")
    logger.info(f"  Reports fetched    : {len(results):,}")
    logger.info(f"  Drug-reaction rows : {len(df):,}")
    logger.info(f"  Unique reactions   : {df['reaction'].nunique():,}")
    logger.info(f"  Unique co-drugs    : {df['drug'].nunique():,}")
    logger.info(f"{'='*50}")
    logger.info("Next step → run analysis:")
    logger.info(f"  python -m src.analysis.ror_analysis --drug {drug_name}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAERS Drug Adverse Event Pipeline")
    parser.add_argument("--drug",   required=True, help="Drug name e.g. aspirin, ibuprofen")
    parser.add_argument("--limit",  type=int, default=1000, help="Max reports to fetch")
    parser.add_argument("--all",    action="store_true", help="Include non-serious events")
    args = parser.parse_args()

    run_pipeline(
        drug_name=args.drug,
        limit=args.limit,
        serious_only=not args.all,
    )
