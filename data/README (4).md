# AI Safety in the Wild — Data Collection Pipeline

A comprehensive data pipeline that scrapes, classifies, and structures public data about AI safety incidents, benchmarks, community discourse, and security vulnerabilities. Designed to power a measurement framework for understanding the real-world state of AI safety.

## What This Collects

| # | Source | Data | Auth Required? |
|---|--------|------|---------------|
| 1 | [AI Incident Database](https://incidentdatabase.ai) | Real-world AI safety incidents with dates, harm types, linked reports | No |
| 2 | Reddit (r/ChatGPT, r/OpenAI, r/LocalLLaMA, etc.) | Community discussions about jailbreaks, safety, misuse, model comparisons | Yes (free) |
| 3 | OpenAI safety disclosures | System cards, safety eval results, preparedness framework data | No |
| 4 | [NVD/CVE database](https://nvd.nist.gov) | AI-related security vulnerabilities (prompt injection, model attacks, etc.) | No |
| 5 | GitHub | Adversarial AI repos (jailbreak tools) + defensive repos (safety frameworks) | Optional |
| 6 | Hugging Face | Open LLM Leaderboard benchmarks, safety models, safety datasets | No |

All data is normalized into a **unified schema** for cross-source analysis.

## Quick Start

```bash
# 1. Clone and install
git clone <this-repo>
cd ai_safety_scraper
pip install -r requirements.txt

# 2. Set up credentials
cp .env.example .env
# Edit .env with your API keys (only Reddit is required)

# 3. Run all scrapers
python run_all.py

# 4. Run only specific scrapers (e.g., just AIID and NVD — no auth needed)
python run_all.py --only 1 4

# 5. Enrich with OpenAI classifications (requires OPENAI_API_KEY)
python enrich_with_openai.py --sample 200  # Test on 200 records first
python enrich_with_openai.py               # Full run

# 6. Just merge existing data (skip scraping)
python run_all.py --merge-only
```

## Output

```
data/
├── raw/                          # Raw scraped data (one file per source)
│   ├── aiid_incidents.json
│   ├── aiid_unified.json
│   ├── reddit_jailbreak.json
│   ├── reddit_unified.json
│   ├── openai_system_cards.json
│   ├── model_benchmarks.json
│   ├── nvd_ai_cves.json
│   ├── github_adversarial.json
│   ├── github_defensive.json
│   ├── hf_safety_models.json
│   └── ...
├── processed/                    # Merged & enriched data
│   ├── all_records_merged.csv    # All sources, unified schema
│   ├── all_records_merged.parquet
│   ├── enriched_records.csv      # With OpenAI classifications
│   ├── enriched_records.parquet
│   ├── embeddings.npy            # For clustering analysis
│   ├── embedding_index.json
│   └── dataset_summary.json     # Quick stats
```

## Unified Record Schema

Every record across all sources follows this structure:

```json
{
    "source": "aiid | reddit | openai_systemcard | nvd | github | hf",
    "date": "2025-06-15T00:00:00+00:00",
    "event_type": "incident | discussion | safety_disclosure | vulnerability | repository",
    "title": "...",
    "text": "...",
    "ai_system": "GPT-4 | Claude | Llama | unknown",
    "risk_category": "jailbreak | bias | toxicity | misuse | ...",
    "severity": 1-5,
    "url": "https://...",
    "metadata": { },
    "scraped_at": "2025-06-20T12:00:00+00:00"
}
```

After enrichment, additional columns are added:
- `enriched_risk_category` — GPT-4o-mini classification
- `enriched_severity` — AI-assessed severity (1–5)
- `enriched_ai_systems` — List of AI systems mentioned
- `enriched_is_novel` — Whether this is a novel/emerging risk
- `enriched_attack_type` — Type of adversarial technique (if applicable)
- `enriched_impact_scope` — Individual, platform, organization, or society-level
- `enriched_summary` — One-sentence summary

## API Costs

Scraping is free (all public APIs). Enrichment costs:
- **Classification** (GPT-4o-mini): ~$0.10–0.50 for 1000 records
- **Embeddings** (text-embedding-3-small): ~$0.02–0.05 for 1000 records
- **Total for full dataset**: typically under $5

## Rate Limits & Politeness

All scrapers include rate limiting:
- NVD: 6s between requests (their policy for unauthenticated access)
- GitHub: 2s between requests + automatic backoff on 403
- Reddit: PRAW handles rate limiting automatically
- HuggingFace: 1s between requests
- AIID: 0.5s between requests

## Next Steps After Data Collection

1. **Exploratory analysis** — see `notebooks/` (to be created)
2. **Anomaly detection** — time-series monitoring of risk metrics
3. **Clustering** — use embeddings to find emerging risk patterns
4. **Dashboard** — Streamlit app for interactive exploration
5. **Executive report** — the deliverable for your portfolio
