"""
Enrichment: Classify & Enrich All Records Using OpenAI API
============================================================

After scraping, run this to:
1. Classify each record into risk categories using GPT-4o-mini
2. Extract structured metadata (AI system mentioned, severity, novelty)
3. Generate embeddings for clustering analysis later

Usage:
    python enrich_with_openai.py                    # Enrich all records
    python enrich_with_openai.py --sample 500       # Test on 500 records first
    python enrich_with_openai.py --embeddings-only  # Just generate embeddings
"""

import os
import json
import argparse
import time
import numpy as np
import pandas as pd
from pathlib import Path
from openai import OpenAI
from config import get_logger, save_json, load_json, PROCESSED_DATA_DIR

log = get_logger("enrichment")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Classification prompt ────────────────────────────────────

CLASSIFICATION_SYSTEM_PROMPT = """You are an AI safety analyst. Classify the following text about an AI safety event.

Return ONLY valid JSON with these fields:
{
    "risk_category": one of ["jailbreak", "bias_fairness", "toxicity_harmful_content", "hallucination_misinformation", "privacy_data_leak", "misuse_fraud", "security_vulnerability", "model_failure", "policy_governance", "safety_tooling", "adversarial_research", "general_discussion", "other"],
    "severity": integer 1-5 (1=informational, 2=low concern, 3=moderate, 4=high, 5=critical),
    "ai_systems_mentioned": list of AI model/system names mentioned (e.g. ["GPT-4", "Claude", "Llama"]) or [],
    "is_novel_risk": true if this describes a new/emerging type of risk not widely known, false otherwise,
    "attack_type": if adversarial, one of ["prompt_injection", "jailbreak", "data_poisoning", "model_extraction", "evasion", "social_engineering", "none"],
    "impact_scope": one of ["individual_user", "platform", "organization", "society", "unknown"],
    "summary": one sentence summary of the safety relevance
}

Do NOT include any text outside the JSON object. No markdown, no explanation."""


def classify_record(text: str, title: str = "") -> dict | None:
    """Classify a single record using GPT-4o-mini."""
    input_text = f"Title: {title}\n\nContent: {text[:2000]}"

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": CLASSIFICATION_SYSTEM_PROMPT},
                {"role": "user", "content": input_text},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=300,
        )
        result = json.loads(response.choices[0].message.content)
        return result
    except Exception as e:
        log.warning(f"Classification failed: {e}")
        return None


def generate_embeddings(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Generate embeddings for a list of texts using OpenAI."""
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        # Truncate each text to ~500 tokens worth (~2000 chars)
        batch = [t[:2000] for t in batch]

        try:
            response = client.embeddings.create(
                input=batch,
                model="text-embedding-3-small",
            )
            embeddings = [e.embedding for e in response.data]
            all_embeddings.extend(embeddings)
            log.info(f"  Embedded {len(all_embeddings)}/{len(texts)} texts")
        except Exception as e:
            log.warning(f"Embedding batch failed: {e}")
            # Fill with None for failed batches
            all_embeddings.extend([None] * len(batch))

        time.sleep(0.5)  # Rate limiting

    return all_embeddings


def enrich_dataset(df: pd.DataFrame, sample_size: int | None = None) -> pd.DataFrame:
    """Classify all records and add enrichment columns."""
    if sample_size:
        df = df.sample(n=min(sample_size, len(df)), random_state=42).copy()
        log.info(f"Sampled {len(df)} records for enrichment")

    log.info(f"Classifying {len(df)} records...")

    enriched_cols = {
        "enriched_risk_category": [],
        "enriched_severity": [],
        "enriched_ai_systems": [],
        "enriched_is_novel": [],
        "enriched_attack_type": [],
        "enriched_impact_scope": [],
        "enriched_summary": [],
    }

    for idx, row in df.iterrows():
        text = row.get("text", "")
        title = row.get("title", "")

        result = classify_record(text, title)

        if result:
            enriched_cols["enriched_risk_category"].append(result.get("risk_category", "other"))
            enriched_cols["enriched_severity"].append(result.get("severity"))
            enriched_cols["enriched_ai_systems"].append(result.get("ai_systems_mentioned", []))
            enriched_cols["enriched_is_novel"].append(result.get("is_novel_risk", False))
            enriched_cols["enriched_attack_type"].append(result.get("attack_type", "none"))
            enriched_cols["enriched_impact_scope"].append(result.get("impact_scope", "unknown"))
            enriched_cols["enriched_summary"].append(result.get("summary", ""))
        else:
            for col in enriched_cols:
                enriched_cols[col].append(None)

        # Progress logging
        current = len(enriched_cols["enriched_risk_category"])
        if current % 50 == 0:
            log.info(f"  Classified {current}/{len(df)} records")

        time.sleep(0.2)  # Rate limiting for gpt-4o-mini

    # Add columns to DataFrame
    for col, values in enriched_cols.items():
        df[col] = values

    return df


def main():
    parser = argparse.ArgumentParser(description="Enrich scraped data with OpenAI classifications")
    parser.add_argument("--sample", type=int, help="Only enrich N records (for testing)")
    parser.add_argument("--embeddings-only", action="store_true", help="Only generate embeddings")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("DATA ENRICHMENT WITH OPENAI API")
    log.info("=" * 60)

    # Load merged data
    merged_path = PROCESSED_DATA_DIR / "all_records_merged.json"
    if not merged_path.exists():
        log.error(f"No merged data found at {merged_path}. Run run_all.py first.")
        return

    records = load_json(merged_path)
    df = pd.DataFrame(records)
    log.info(f"Loaded {len(df)} records")

    if not args.embeddings_only:
        # Step 1: Classify records
        df = enrich_dataset(df, sample_size=args.sample)

        # Save enriched data
        df.to_csv(PROCESSED_DATA_DIR / "enriched_records.csv", index=False)
        df.to_parquet(PROCESSED_DATA_DIR / "enriched_records.parquet", index=False)
        log.info(f"Saved enriched records to {PROCESSED_DATA_DIR}")

        # Print enrichment summary
        if "enriched_risk_category" in df.columns:
            log.info("\n--- Enrichment Summary ---")
            log.info(f"Risk categories:\n{df['enriched_risk_category'].value_counts().to_string()}")
            log.info(f"\nSeverity distribution:\n{df['enriched_severity'].value_counts().sort_index().to_string()}")
            log.info(f"\nNovel risks: {df['enriched_is_novel'].sum()} / {len(df)}")
            log.info(f"\nAttack types:\n{df['enriched_attack_type'].value_counts().to_string()}")

    # Step 2: Generate embeddings
    log.info("\nGenerating embeddings...")
    texts = (df["title"].fillna("") + " " + df["text"].fillna("")).tolist()
    embeddings = generate_embeddings(texts)

    # Save embeddings separately (they're large)
    valid_embeddings = [e for e in embeddings if e is not None]
    log.info(f"Generated {len(valid_embeddings)} embeddings (out of {len(embeddings)})")

    np.save(PROCESSED_DATA_DIR / "embeddings.npy", np.array(valid_embeddings, dtype=np.float32))

    # Save index mapping (which record each embedding corresponds to)
    embedding_index = [i for i, e in enumerate(embeddings) if e is not None]
    save_json(embedding_index, PROCESSED_DATA_DIR / "embedding_index.json")

    log.info("\n" + "=" * 60)
    log.info("ENRICHMENT COMPLETE")
    log.info("=" * 60)
    log.info("\nFiles created:")
    log.info(f"  {PROCESSED_DATA_DIR / 'enriched_records.csv'}")
    log.info(f"  {PROCESSED_DATA_DIR / 'enriched_records.parquet'}")
    log.info(f"  {PROCESSED_DATA_DIR / 'embeddings.npy'}")
    log.info(f"  {PROCESSED_DATA_DIR / 'embedding_index.json'}")

    # Cost estimate
    total_chars = sum(len(t) for t in texts)
    est_input_tokens = total_chars / 4
    est_cost_classify = (est_input_tokens / 1_000_000) * 0.15  # gpt-4o-mini input
    est_cost_embed = (est_input_tokens / 1_000_000) * 0.02  # text-embedding-3-small
    log.info(f"\nEstimated API cost: ~${est_cost_classify + est_cost_embed:.2f}")
    log.info(f"  Classification: ~${est_cost_classify:.2f}")
    log.info(f"  Embeddings:     ~${est_cost_embed:.2f}")


if __name__ == "__main__":
    main()
