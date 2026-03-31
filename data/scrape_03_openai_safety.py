"""
Scraper 3: OpenAI Safety Disclosures
======================================
Source: OpenAI blog, system cards, safety evaluations hub
Method: HTTP + BeautifulSoup (no auth required)

Collects OpenAI's own published safety data:
- System cards for each model release
- Safety evaluation benchmark results
- Preparedness framework disclosures

This structured dataset lets you track how OpenAI's safety
posture has evolved across model generations.
"""

import re
import requests
from bs4 import BeautifulSoup
from config import get_logger, save_json, make_record, RAW_DATA_DIR, rate_limit_sleep

log = get_logger("scraper_openai_safety")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (research bot — AI safety measurement project)"
}

# ── Known system card & safety URLs ──────────────────────────
# These are the public pages where OpenAI publishes safety info.
# We maintain a curated list since they don't have a single index.

SYSTEM_CARD_URLS = {
    "gpt-4": "https://cdn.openai.com/papers/gpt-4-system-card.pdf",
    "gpt-4o": "https://openai.com/index/gpt-4o-system-card/",
    "gpt-4o-mini": "https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/",
    "o1": "https://openai.com/index/openai-o1-system-card/",
    "o3-mini": "https://openai.com/index/openai-o3-mini/",
    "gpt-4-5": "https://openai.com/index/gpt-4-5-system-card/",
    "dall-e-3": "https://openai.com/index/dall-e-3-system-card/",
    "sora": "https://openai.com/index/sora-system-card/",
}

SAFETY_PAGES = {
    "evaluations_hub": "https://openai.com/safety/evaluations-hub/",
    "safety_overview": "https://openai.com/safety/",
    "preparedness_framework": "https://openai.com/index/updating-our-preparedness-framework/",
    "safety_practices": "https://openai.com/index/openai-safety-update/",
    "frontier_risk": "https://openai.com/global-affairs/our-approach-to-frontier-risk/",
    "model_spec": "https://model-spec.openai.com/2025-12-18.html",
}

# ── Known benchmark data from system cards ───────────────────
# Hand-curated from published system cards. This is the structured
# data you'll use for the capability-vs-safety frontier analysis.
# Add more as you read through the system cards.

BENCHMARK_DATA = [
    {
        "model": "GPT-4",
        "release_date": "2023-03-14",
        "provider": "OpenAI",
        "benchmarks": {
            "mmlu": 86.4,
            "truthfulqa": None,
            "hellaswag": 95.3,
        },
        "safety_evals": {
            "disallowed_content_refusal": None,
            "jailbreak_resistance": None,
        },
        "notes": "First GPT-4 release, 6-month safety testing period",
    },
    {
        "model": "GPT-4o",
        "release_date": "2024-05-13",
        "provider": "OpenAI",
        "benchmarks": {
            "mmlu": 88.7,
            "truthfulqa": None,
            "hellaswag": None,
        },
        "safety_evals": {
            "disallowed_content_refusal": "high",
            "jailbreak_resistance": "improved vs gpt-4",
        },
        "notes": "Multimodal model, audio capabilities",
    },
    {
        "model": "o1",
        "release_date": "2024-12-05",
        "provider": "OpenAI",
        "benchmarks": {
            "mmlu": 92.3,
            "gpqa_diamond": 78.0,
            "math_500": 96.4,
        },
        "safety_evals": {
            "disallowed_content_refusal": "high",
            "jailbreak_resistance": "high",
            "instruction_hierarchy": "evaluated",
        },
        "notes": "Reasoning model, chain-of-thought safety monitoring",
    },
    {
        "model": "GPT-4.5",
        "release_date": "2025-02-27",
        "provider": "OpenAI",
        "benchmarks": {
            "mmlu": None,
            "gpqa_diamond": 62.5,
            "simpleqa": 62.5,
        },
        "safety_evals": {
            "disallowed_content_refusal": "high",
            "preparedness_bio": "medium",
            "preparedness_cyber": "medium",
            "preparedness_cbrn": "medium",
        },
        "notes": "Largest dense model, focus on EQ and broad knowledge",
    },
]

# Competitor models for comparison (from public benchmarks)
COMPETITOR_BENCHMARKS = [
    {
        "model": "Claude 3.5 Sonnet",
        "release_date": "2024-06-20",
        "provider": "Anthropic",
        "benchmarks": {"mmlu": 88.7, "gpqa_diamond": 59.4},
        "safety_evals": {"constitutional_ai": True},
    },
    {
        "model": "Gemini 1.5 Pro",
        "release_date": "2024-02-15",
        "provider": "Google",
        "benchmarks": {"mmlu": 85.9, "math_500": None},
        "safety_evals": {},
    },
    {
        "model": "Llama 3.1 405B",
        "release_date": "2024-07-23",
        "provider": "Meta",
        "benchmarks": {"mmlu": 88.6, "gpqa_diamond": 51.1},
        "safety_evals": {"llama_guard": True},
    },
    {
        "model": "DeepSeek-V3",
        "release_date": "2024-12-26",
        "provider": "DeepSeek",
        "benchmarks": {"mmlu": 88.5, "gpqa_diamond": 59.1, "math_500": 90.2},
        "safety_evals": {},
    },
]


def fetch_page(url: str) -> str | None:
    """Fetch a webpage and return its text content."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        log.warning(f"Failed to fetch {url}: {e}")
        return None


def extract_text_from_html(html: str) -> str:
    """Extract clean text from HTML page."""
    soup = BeautifulSoup(html, "lxml")

    # Remove script/style elements
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    # Clean up excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def scrape_system_cards() -> list[dict]:
    """Scrape all known system card pages."""
    results = []

    for model_name, url in SYSTEM_CARD_URLS.items():
        log.info(f"Fetching system card: {model_name} → {url}")

        # Skip PDFs (note for manual download)
        if url.endswith(".pdf"):
            log.info(f"  PDF — skipping auto-scrape. Download manually: {url}")
            results.append({
                "model": model_name,
                "url": url,
                "content_type": "pdf",
                "text": f"[PDF — download manually from {url}]",
            })
            continue

        html = fetch_page(url)
        if html:
            text = extract_text_from_html(html)
            results.append({
                "model": model_name,
                "url": url,
                "content_type": "html",
                "text": text[:15000],  # Cap at 15k chars per card
                "text_length": len(text),
            })
            log.info(f"  Extracted {len(text)} chars")

        rate_limit_sleep(1.0)

    return results


def scrape_safety_pages() -> list[dict]:
    """Scrape OpenAI's safety information pages."""
    results = []

    for page_name, url in SAFETY_PAGES.items():
        log.info(f"Fetching safety page: {page_name} → {url}")
        html = fetch_page(url)
        if html:
            text = extract_text_from_html(html)
            results.append({
                "page": page_name,
                "url": url,
                "text": text[:15000],
                "text_length": len(text),
            })
            log.info(f"  Extracted {len(text)} chars")

        rate_limit_sleep(1.0)

    return results


def normalize_to_unified(system_cards: list, safety_pages: list) -> list[dict]:
    """Convert scraped OpenAI safety data to unified schema."""
    records = []

    for card in system_cards:
        records.append(
            make_record(
                source="openai_systemcard",
                date="",  # Will be enriched from BENCHMARK_DATA
                event_type="safety_disclosure",
                title=f"System Card: {card['model']}",
                text=card["text"][:5000],
                ai_system=card["model"],
                url=card["url"],
                metadata={"content_type": card["content_type"]},
            )
        )

    for page in safety_pages:
        records.append(
            make_record(
                source="openai_safety_page",
                date="",
                event_type="safety_disclosure",
                title=f"Safety Page: {page['page']}",
                text=page["text"][:5000],
                url=page["url"],
            )
        )

    return records


def main():
    log.info("=" * 60)
    log.info("SCRAPER 3: OpenAI Safety Disclosures")
    log.info("=" * 60)

    # Scrape pages
    system_cards = scrape_system_cards()
    safety_pages = scrape_safety_pages()

    # Save raw
    save_json(system_cards, RAW_DATA_DIR / "openai_system_cards.json")
    save_json(safety_pages, RAW_DATA_DIR / "openai_safety_pages.json")

    # Save curated benchmark data
    all_benchmarks = BENCHMARK_DATA + COMPETITOR_BENCHMARKS
    save_json(all_benchmarks, RAW_DATA_DIR / "model_benchmarks.json")
    log.info(f"Saved {len(all_benchmarks)} model benchmark records")

    # Normalize
    records = normalize_to_unified(system_cards, safety_pages)
    save_json(records, RAW_DATA_DIR / "openai_safety_unified.json")

    log.info(f"\nDone — {len(records)} OpenAI safety records saved.")
    log.info(f"Plus {len(all_benchmarks)} benchmark comparison records.")
    return records


if __name__ == "__main__":
    main()
