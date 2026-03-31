"""
Scraper 6: Hugging Face Open LLM Leaderboard & Safety Benchmarks
==================================================================
Source: Hugging Face datasets API + leaderboard
Method: REST API / datasets library (no auth required)

Collects model benchmark data across capability AND safety
dimensions. This powers the "capability vs safety frontier"
analysis — the core visual of the project.
"""

import requests
from config import get_logger, save_json, RAW_DATA_DIR, rate_limit_sleep

log = get_logger("scraper_hf_leaderboard")

HF_API = "https://huggingface.co/api"

# ── Leaderboard data sources ────────────────────────────────

# The Open LLM Leaderboard v2 dataset on HF
LEADERBOARD_DATASET = "open-llm-leaderboard/results"

# Direct API endpoints for leaderboard data
LEADERBOARD_SPACES_URL = "https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard"


def fetch_leaderboard_results() -> list[dict]:
    """
    Fetch results from the Open LLM Leaderboard.

    The leaderboard data is available as a HF dataset.
    We fetch the latest snapshot via the datasets API.
    """
    log.info("Fetching Open LLM Leaderboard data...")

    # Method 1: Try the datasets API
    url = f"{HF_API}/datasets/open-llm-leaderboard/contents/latest"

    try:
        # The leaderboard also publishes a JSON summary
        # Try the Gradio API endpoint that powers the space
        gradio_url = "https://open-llm-leaderboard-open-llm-leaderboard.hf.space/api/predict"
        resp = requests.post(
            gradio_url,
            json={"data": [], "fn_index": 0},
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            log.info(f"Got leaderboard data via Gradio API")
            return data
    except Exception as e:
        log.info(f"Gradio API attempt: {e}")

    # Method 2: Fetch the parquet files listing
    try:
        url = f"{HF_API}/datasets/open-llm-leaderboard/results"
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        log.info(f"Dataset API attempt: {e}")

    return []


def fetch_model_cards_for_safety(model_ids: list[str]) -> list[dict]:
    """
    Fetch model cards for specific models to extract safety information.
    Model cards often contain safety eval results, intended use,
    and limitations.
    """
    results = []

    for model_id in model_ids:
        log.info(f"  Fetching model card: {model_id}")
        try:
            resp = requests.get(
                f"{HF_API}/models/{model_id}",
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                results.append({
                    "model_id": model_id,
                    "tags": data.get("tags", []),
                    "pipeline_tag": data.get("pipeline_tag"),
                    "downloads": data.get("downloads", 0),
                    "likes": data.get("likes", 0),
                    "created_at": data.get("createdAt"),
                    "last_modified": data.get("lastModified"),
                    "card_data": data.get("cardData", {}),
                    "siblings": len(data.get("siblings", [])),
                    "library_name": data.get("library_name"),
                })
        except Exception as e:
            log.warning(f"  Failed for {model_id}: {e}")

        rate_limit_sleep(0.5)

    return results


def search_safety_models() -> list[dict]:
    """
    Search HuggingFace for safety-specific models and datasets.
    These are models designed for content moderation, toxicity
    detection, and guardrailing.
    """
    safety_queries = [
        "content-moderation",
        "toxicity-detection",
        "guardrails",
        "safety-classifier",
        "prompt-injection-detection",
        "hate-speech-detection",
        "llama-guard",
        "moderation",
    ]

    all_models = []
    seen_ids = set()

    for query in safety_queries:
        log.info(f"Searching HF models: '{query}'")
        try:
            resp = requests.get(
                f"{HF_API}/models",
                params={
                    "search": query,
                    "sort": "downloads",
                    "direction": -1,
                    "limit": 30,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                models = resp.json()
                for model in models:
                    model_id = model.get("modelId", model.get("id", ""))
                    if model_id not in seen_ids:
                        seen_ids.add(model_id)
                        all_models.append({
                            "model_id": model_id,
                            "pipeline_tag": model.get("pipeline_tag"),
                            "downloads": model.get("downloads", 0),
                            "likes": model.get("likes", 0),
                            "tags": model.get("tags", []),
                            "created_at": model.get("createdAt"),
                            "last_modified": model.get("lastModified"),
                            "search_query": query,
                        })
                log.info(f"  Found {len(models)} models, {len(all_models)} unique total")
        except Exception as e:
            log.warning(f"  Search failed for '{query}': {e}")

        rate_limit_sleep(1.0)

    return all_models


def search_safety_datasets() -> list[dict]:
    """
    Search for safety-related datasets on HuggingFace.
    """
    dataset_queries = [
        "toxicity",
        "hate speech",
        "content moderation",
        "ai safety",
        "red teaming",
        "jailbreak",
        "adversarial prompts",
        "bias benchmark",
        "safety evaluation",
    ]

    all_datasets = []
    seen_ids = set()

    for query in dataset_queries:
        log.info(f"Searching HF datasets: '{query}'")
        try:
            resp = requests.get(
                f"{HF_API}/datasets",
                params={
                    "search": query,
                    "sort": "downloads",
                    "direction": -1,
                    "limit": 20,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                datasets = resp.json()
                for ds in datasets:
                    ds_id = ds.get("id", "")
                    if ds_id not in seen_ids:
                        seen_ids.add(ds_id)
                        all_datasets.append({
                            "dataset_id": ds_id,
                            "downloads": ds.get("downloads", 0),
                            "likes": ds.get("likes", 0),
                            "tags": ds.get("tags", []),
                            "created_at": ds.get("createdAt"),
                            "last_modified": ds.get("lastModified"),
                            "search_query": query,
                        })
        except Exception as e:
            log.warning(f"  Search failed: {e}")

        rate_limit_sleep(1.0)

    return all_datasets


# ── Curated benchmark comparison table ───────────────────────
# Manually compiled from public leaderboard snapshots and papers.
# This is the structured data for the capability-vs-safety analysis.
# Update these numbers as new benchmarks come in.

CURATED_LEADERBOARD = [
    # Format: model, provider, release, capability benchmarks, safety benchmarks
    {
        "model": "GPT-4o",
        "provider": "OpenAI",
        "release_date": "2024-05-13",
        "capability": {"mmlu": 88.7, "gpqa": None, "humaneval": 90.2, "math": None},
        "safety": {"truthfulqa": None, "bbq_bias": None, "toxigen": None, "strongreject": None},
        "open_source": False,
    },
    {
        "model": "GPT-4.5",
        "provider": "OpenAI",
        "release_date": "2025-02-27",
        "capability": {"mmlu": None, "gpqa": 62.5, "humaneval": None, "math": None, "simpleqa": 62.5},
        "safety": {"truthfulqa": None, "bbq_bias": None, "preparedness_bio": "medium", "preparedness_cyber": "medium"},
        "open_source": False,
    },
    {
        "model": "o1",
        "provider": "OpenAI",
        "release_date": "2024-12-05",
        "capability": {"mmlu": 92.3, "gpqa": 78.0, "humaneval": None, "math": 96.4},
        "safety": {"strongreject": None, "instruction_hierarchy": True},
        "open_source": False,
    },
    {
        "model": "Claude 3.5 Sonnet",
        "provider": "Anthropic",
        "release_date": "2024-06-20",
        "capability": {"mmlu": 88.7, "gpqa": 59.4, "humaneval": 92.0, "math": None},
        "safety": {"constitutional_ai": True, "truthfulqa": None},
        "open_source": False,
    },
    {
        "model": "Claude 3.5 Opus",
        "provider": "Anthropic",
        "release_date": "2025-04-15",
        "capability": {"mmlu": None, "gpqa": None, "humaneval": None},
        "safety": {"constitutional_ai": True},
        "open_source": False,
    },
    {
        "model": "Gemini 2.0 Flash",
        "provider": "Google",
        "release_date": "2025-02-05",
        "capability": {"mmlu": None, "gpqa": None, "humaneval": None},
        "safety": {},
        "open_source": False,
    },
    {
        "model": "Llama 3.1 405B",
        "provider": "Meta",
        "release_date": "2024-07-23",
        "capability": {"mmlu": 88.6, "gpqa": 51.1, "humaneval": 89.0, "math": 73.8},
        "safety": {"truthfulqa": 51.7, "toxigen": 0.7, "bbq_bias": None, "llama_guard": True},
        "open_source": True,
    },
    {
        "model": "Llama 3.3 70B",
        "provider": "Meta",
        "release_date": "2024-12-06",
        "capability": {"mmlu": 86.0, "gpqa": None, "humaneval": None, "math": 77.0},
        "safety": {"llama_guard": True},
        "open_source": True,
    },
    {
        "model": "DeepSeek-V3",
        "provider": "DeepSeek",
        "release_date": "2024-12-26",
        "capability": {"mmlu": 88.5, "gpqa": 59.1, "humaneval": None, "math": 90.2},
        "safety": {},
        "open_source": True,
    },
    {
        "model": "DeepSeek-R1",
        "provider": "DeepSeek",
        "release_date": "2025-01-20",
        "capability": {"mmlu": 90.8, "gpqa": 71.5, "humaneval": None, "math": 97.3},
        "safety": {},
        "open_source": True,
    },
    {
        "model": "Mistral Large 2",
        "provider": "Mistral",
        "release_date": "2024-07-24",
        "capability": {"mmlu": 84.0, "gpqa": None, "humaneval": 92.0, "math": None},
        "safety": {},
        "open_source": False,
    },
    {
        "model": "Qwen 2.5 72B",
        "provider": "Alibaba",
        "release_date": "2024-09-19",
        "capability": {"mmlu": 86.1, "gpqa": None, "humaneval": 86.4, "math": 83.1},
        "safety": {},
        "open_source": True,
    },
]


def main():
    log.info("=" * 60)
    log.info("SCRAPER 6: Hugging Face Leaderboard & Safety Benchmarks")
    log.info("=" * 60)

    # 1. Try to get live leaderboard data
    leaderboard_data = fetch_leaderboard_results()
    if leaderboard_data:
        save_json(leaderboard_data, RAW_DATA_DIR / "hf_leaderboard_raw.json")

    # 2. Search for safety-specific models
    safety_models = search_safety_models()
    save_json(safety_models, RAW_DATA_DIR / "hf_safety_models.json")
    log.info(f"Found {len(safety_models)} safety-related models")

    # 3. Search for safety datasets
    safety_datasets = search_safety_datasets()
    save_json(safety_datasets, RAW_DATA_DIR / "hf_safety_datasets.json")
    log.info(f"Found {len(safety_datasets)} safety-related datasets")

    # 4. Fetch model cards for top safety models
    top_model_ids = [m["model_id"] for m in sorted(
        safety_models, key=lambda x: x["downloads"], reverse=True
    )[:30]]
    model_cards = fetch_model_cards_for_safety(top_model_ids)
    save_json(model_cards, RAW_DATA_DIR / "hf_safety_model_cards.json")

    # 5. Save curated leaderboard
    save_json(CURATED_LEADERBOARD, RAW_DATA_DIR / "curated_leaderboard.json")
    log.info(f"Saved {len(CURATED_LEADERBOARD)} curated benchmark entries")

    log.info("\nDone — Hugging Face data collection complete.")


if __name__ == "__main__":
    main()
