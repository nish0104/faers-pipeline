"""
src/ingestion/faers_fetcher.py
-------------------------------
Fetches adverse event reports from the free FDA FAERS API.
No API key required.

FDA API docs: https://open.fda.gov/apis/drug/event/

Usage:
    python -m src.ingestion.faers_fetcher --drug "aspirin" --limit 1000
"""

import time
import json
import requests
from pathlib import Path
from loguru import logger

# ── Constants ─────────────────────────────────────────────────────────────────

BASE_URL   = "https://api.fda.gov/drug/event.json"
RAW_DIR    = Path("data/raw")
# FDA allows 240 requests/minute without a key — we stay safe
REQUEST_DELAY = 0.3


# ── Single Page Fetcher ───────────────────────────────────────────────────────

def fetch_page(drug_name: str, skip: int = 0, limit: int = 100) -> dict:
    """
    Fetch one page of adverse event reports for a drug.

    Args:
        drug_name: Drug name to search (e.g. "aspirin", "ibuprofen")
        skip:      Number of records to skip (for pagination)
        limit:     Records per page (max 100 per FDA API rules)

    Returns:
        Raw API response as dict
    """
    params = {
        "search": f'patient.drug.medicinalproduct:"{drug_name}"',
        "limit":  min(limit, 100),  # FDA max is 100 per request
        "skip":   skip,
    }

    resp = requests.get(BASE_URL, params=params, timeout=30)

    # Handle rate limiting
    if resp.status_code == 429:
        logger.warning("Rate limited — waiting 5 seconds...")
        time.sleep(5)
        return fetch_page(drug_name, skip, limit)

    # Handle no results
    if resp.status_code == 404:
        logger.warning(f"No results found for drug: {drug_name}")
        return {"results": [], "meta": {"results": {"total": 0}}}

    resp.raise_for_status()
    time.sleep(REQUEST_DELAY)
    return resp.json()


# ── Full Drug Fetcher ─────────────────────────────────────────────────────────

def fetch_drug_events(
    drug_name: str,
    limit: int = 1000,
    serious_only: bool = True,
) -> list[dict]:
    """
    Fetch up to `limit` adverse event reports for a drug.

    Args:
        drug_name:    Drug name to search
        limit:        Total records to fetch (fetches in pages of 100)
        serious_only: If True, only fetch serious adverse events
                      (hospitalization, death, life-threatening)

    Returns:
        List of raw adverse event report dicts
    """
    drug_name = drug_name.lower().strip()
    logger.info(f"Fetching adverse events for: {drug_name} (limit={limit})")

    # Build search query
    if serious_only:
        # serious=1 means hospitalization, disability, death, or life-threatening
        search = f'patient.drug.medicinalproduct:"{drug_name}"+AND+serious:1'
    else:
        search = f'patient.drug.medicinalproduct:"{drug_name}"'

    all_results = []
    page_size   = 100
    skip        = 0

    # First request to get total count
    first_page = requests.get(
        BASE_URL,
        params={"search": search, "limit": 1, "skip": 0},
        timeout=30,
    )

    if first_page.status_code == 404:
        logger.warning(f"No adverse events found for '{drug_name}'")
        return []

    total_available = first_page.json().get("meta", {}).get("results", {}).get("total", 0)
    total_to_fetch  = min(limit, total_available)
    logger.info(f"Total available: {total_available:,} | Fetching: {total_to_fetch:,}")

    # Paginate through results
    while len(all_results) < total_to_fetch:
        remaining = total_to_fetch - len(all_results)
        page_limit = min(page_size, remaining)

        logger.info(f"  Fetching page: skip={skip}, limit={page_limit}")

        params = {
            "search": search,
            "limit":  page_limit,
            "skip":   skip,
        }
        resp = requests.get(BASE_URL, params=params, timeout=30)

        if resp.status_code == 429:
            logger.warning("Rate limited — waiting 5 seconds...")
            time.sleep(5)
            continue

        if resp.status_code != 200:
            logger.warning(f"  Got status {resp.status_code} — stopping pagination")
            break

        data    = resp.json()
        results = data.get("results", [])

        if not results:
            break

        all_results.extend(results)
        skip += len(results)
        time.sleep(REQUEST_DELAY)

    logger.success(f"Fetched {len(all_results):,} adverse event reports for '{drug_name}'")
    return all_results


# ── Save Raw Data ─────────────────────────────────────────────────────────────

def save_raw(drug_name: str, results: list[dict]) -> Path:
    """Save raw API results to JSON file."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = drug_name.replace(" ", "_").lower()
    out_path  = RAW_DIR / f"{safe_name}_events.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.success(f"Saved raw data: {out_path} ({len(results):,} records)")
    return out_path


# ── Drug Combination Fetcher ──────────────────────────────────────────────────

def fetch_drug_combination_events(
    drug_a: str,
    drug_b: str,
    limit: int = 500,
) -> list[dict]:
    """
    Fetch adverse events where BOTH drug_a AND drug_b were taken together.
    This is used to find dangerous drug combinations.
    """
    logger.info(f"Fetching co-occurrence events: {drug_a} + {drug_b}")

    search = (
        f'patient.drug.medicinalproduct:"{drug_a.lower()}"'
        f'+AND+patient.drug.medicinalproduct:"{drug_b.lower()}"'
        f'+AND+serious:1'
    )

    all_results = []
    skip = 0

    while len(all_results) < limit:
        remaining  = limit - len(all_results)
        page_limit = min(100, remaining)
        params     = {"search": search, "limit": page_limit, "skip": skip}
        resp       = requests.get(BASE_URL, params=params, timeout=30)

        if resp.status_code in (404, 400):
            break
        if resp.status_code == 429:
            time.sleep(5)
            continue

        data    = resp.json()
        results = data.get("results", [])
        if not results:
            break

        all_results.extend(results)
        skip += len(results)
        time.sleep(REQUEST_DELAY)

    logger.info(f"  Found {len(all_results)} co-occurrence reports")
    return all_results


# ── Get Total Count for a Drug ────────────────────────────────────────────────

def get_drug_total_count(drug_name: str) -> int:
    """Get total number of serious adverse event reports for a drug."""
    search = f'patient.drug.medicinalproduct:"{drug_name.lower()}"+AND+serious:1'
    resp   = requests.get(BASE_URL, params={"search": search, "limit": 1}, timeout=30)
    if resp.status_code != 200:
        return 0
    return resp.json().get("meta", {}).get("results", {}).get("total", 0)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch FDA FAERS adverse event data")
    parser.add_argument("--drug",   required=True, help="Drug name e.g. aspirin")
    parser.add_argument("--limit",  type=int, default=1000, help="Max records to fetch")
    parser.add_argument("--all",    action="store_true", help="Include non-serious events too")
    args = parser.parse_args()

    results = fetch_drug_events(
        drug_name=args.drug,
        limit=args.limit,
        serious_only=not args.all,
    )

    if results:
        save_raw(args.drug, results)
        print(f"\nSample report keys: {list(results[0].keys())}")
