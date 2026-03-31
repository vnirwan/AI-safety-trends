"""
Master Runner: Run All Scrapers & Merge Data
=============================================

Usage:
    python run_all.py              # Run everything
    python run_all.py --only 1 3   # Run only scrapers 1 and 3
    python run_all.py --merge-only # Skip scraping, just merge existing data
"""

import argparse
import sys
import traceback
import pandas as pd
from pathlib import Path
from config import get_logger, save_json, load_json, RAW_DATA_DIR, PROCESSED_DATA_DIR

log = get_logger("runner")

# ── Scraper registry ─────────────────────────────────────────

SCRAPERS = {
    1: {"name": "AI Incident Database (AIID)", "module": "scrape_01_aiid", "auth": False},
    2: {"name": "Reddit AI Safety Discussions", "module": "scrape_02_reddit", "auth": True},
    3: {"name": "OpenAI Safety Disclosures", "module": "scrape_03_openai_safety", "auth": False},
    4: {"name": "AI Security Vulnerabilities (NVD)", "module": "scrape_04_nvd", "auth": False},
    5: {"name": "GitHub AI Safety Repos", "module": "scrape_05_github", "auth": False},
    6: {"name": "HuggingFace Leaderboard & Benchmarks", "module": "scrape_06_hf_leaderboard", "auth": False},
}


def run_scraper(scraper_id: int) -> bool:
    """Run a single scraper by ID. Returns True on success."""
    info = SCRAPERS[scraper_id]
    log.info(f"\n{'='*60}")
    log.info(f"Running scraper {scraper_id}: {info['name']}")
    log.info(f"{'='*60}")

    try:
        module = __import__(info["module"])
        module.main()
        log.info(f"Scraper {scraper_id} completed successfully.")
        return True
    except Exception as e:
        log.error(f"Scraper {scraper_id} FAILED: {e}")
        traceback.print_exc()
        return False


def merge_unified_records() -> pd.DataFrame:
    """
    Merge all *_unified.json files into a single dataset.
    This is the master dataset for analysis.
    """
    log.info("\n" + "=" * 60)
    log.info("Merging all unified records...")
    log.info("=" * 60)

    unified_files = list(RAW_DATA_DIR.glob("*_unified.json"))
    log.info(f"Found {len(unified_files)} unified files:")

    all_records = []
    source_counts = {}

    for f in sorted(unified_files):
        records = load_json(f)
        source = f.stem.replace("_unified", "")
        source_counts[source] = len(records)
        all_records.extend(records)
        log.info(f"  {f.name}: {len(records)} records")

    log.info(f"\nTotal records: {len(all_records)}")

    # Convert to DataFrame
    df = pd.DataFrame(all_records)

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)

    # Sort by date
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    # Save merged dataset
    save_json(all_records, PROCESSED_DATA_DIR / "all_records_merged.json")
    df.to_csv(PROCESSED_DATA_DIR / "all_records_merged.csv", index=False)
    df.to_parquet(PROCESSED_DATA_DIR / "all_records_merged.parquet", index=False)

    # Save summary stats
    summary = {
        "total_records": len(df),
        "sources": source_counts,
        "date_range": {
            "earliest": str(df["date"].min()),
            "latest": str(df["date"].max()),
        },
        "records_by_source": df["source"].value_counts().to_dict(),
        "records_by_event_type": df["event_type"].value_counts().to_dict(),
        "records_by_risk_category": df["risk_category"].value_counts().to_dict(),
        "records_with_dates": int(df["date"].notna().sum()),
        "records_without_dates": int(df["date"].isna().sum()),
    }
    save_json(summary, PROCESSED_DATA_DIR / "dataset_summary.json")

    log.info("\n--- Dataset Summary ---")
    log.info(f"Total records:        {summary['total_records']}")
    log.info(f"Date range:           {summary['date_range']['earliest']} → {summary['date_range']['latest']}")
    log.info(f"By source:            {summary['records_by_source']}")
    log.info(f"By event type:        {summary['records_by_event_type']}")
    log.info(f"By risk category:     {summary['records_by_risk_category']}")

    return df


def print_data_quality_report(df: pd.DataFrame) -> None:
    """Print a quick data quality check."""
    log.info("\n--- Data Quality Report ---")
    log.info(f"Missing dates:        {df['date'].isna().sum()} / {len(df)}")
    log.info(f"Missing titles:       {(df['title'] == '').sum()} / {len(df)}")
    log.info(f"Missing text:         {(df['text'] == '').sum()} / {len(df)}")
    log.info(f"Empty risk_category:  {(df['risk_category'] == 'unclassified').sum()} / {len(df)}")
    log.info(f"Duplicate URLs:       {df['url'].duplicated().sum()}")

    # Text length distribution
    df["text_len"] = df["text"].str.len()
    log.info(f"Text length (median): {df['text_len'].median():.0f} chars")
    log.info(f"Text length (mean):   {df['text_len'].mean():.0f} chars")
    log.info(f"Text length (min):    {df['text_len'].min()}")
    log.info(f"Text length (max):    {df['text_len'].max()}")


def main():
    parser = argparse.ArgumentParser(description="Run AI Safety data scrapers")
    parser.add_argument("--only", nargs="+", type=int, help="Run only these scraper IDs")
    parser.add_argument("--merge-only", action="store_true", help="Skip scraping, just merge")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("AI SAFETY DATA COLLECTION PIPELINE")
    log.info("=" * 60)

    if not args.merge_only:
        # Determine which scrapers to run
        scraper_ids = args.only if args.only else list(SCRAPERS.keys())

        log.info(f"Scrapers to run: {scraper_ids}")
        log.info(f"Scrapers requiring auth: {[i for i in scraper_ids if SCRAPERS[i]['auth']]}")

        # Run scrapers
        results = {}
        for sid in scraper_ids:
            results[sid] = run_scraper(sid)

        # Report
        log.info("\n--- Scraper Results ---")
        for sid, success in results.items():
            status = "OK" if success else "FAILED"
            log.info(f"  Scraper {sid} ({SCRAPERS[sid]['name']}): {status}")

    # Merge all data
    df = merge_unified_records()
    print_data_quality_report(df)

    log.info("\n" + "=" * 60)
    log.info("PIPELINE COMPLETE")
    log.info(f"Output files in: {PROCESSED_DATA_DIR}")
    log.info("=" * 60)
    log.info("\nNext steps:")
    log.info("  1. Review data/processed/dataset_summary.json")
    log.info("  2. Run enrichment: python enrich_with_openai.py")
    log.info("  3. Start analysis notebooks")


if __name__ == "__main__":
    main()
