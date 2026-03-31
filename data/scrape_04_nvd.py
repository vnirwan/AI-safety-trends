"""
Scraper 4: AI Security Vulnerabilities (NVD / CVE)
====================================================
Source: NIST National Vulnerability Database API
Method: REST API (no auth required, rate-limited)

Collects CVEs related to AI/ML systems — prompt injection,
model extraction, data poisoning, adversarial attacks, etc.
Tracks volume and severity of AI security issues over time.
"""

import requests
from datetime import datetime, timedelta, timezone
from config import get_logger, save_json, make_record, RAW_DATA_DIR, rate_limit_sleep

log = get_logger("scraper_nvd")

NVD_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"

# AI/ML-related search terms for CVE descriptions
AI_SEARCH_TERMS = [
    "large language model",
    "LLM",
    "prompt injection",
    "machine learning",
    "artificial intelligence",
    "neural network",
    "deep learning",
    "model poisoning",
    "adversarial attack",
    "AI model",
    "chatbot",
    "natural language processing",
    "generative AI",
    "GPT",
    "transformer model",
    "model extraction",
    "training data",
    "data poisoning",
]


def search_nvd(keyword: str, start_index: int = 0, results_per_page: int = 100) -> dict:
    """Query the NVD API for CVEs matching a keyword."""
    params = {
        "keywordSearch": keyword,
        "startIndex": start_index,
        "resultsPerPage": results_per_page,
    }

    try:
        resp = requests.get(NVD_API_URL, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        log.warning(f"NVD query failed for '{keyword}': {e}")
        return {}


def fetch_all_for_keyword(keyword: str) -> list[dict]:
    """Paginate through all NVD results for a given keyword."""
    all_cves = []
    start_index = 0
    results_per_page = 100

    while True:
        data = search_nvd(keyword, start_index, results_per_page)
        vulnerabilities = data.get("vulnerabilities", [])

        if not vulnerabilities:
            break

        all_cves.extend(vulnerabilities)
        total = data.get("totalResults", 0)
        log.info(f"  '{keyword}': fetched {len(all_cves)}/{total}")

        if len(all_cves) >= total:
            break

        start_index += results_per_page
        # NVD rate limit: ~5 requests per 30 seconds without API key
        rate_limit_sleep(6.0)

    return all_cves


def extract_cve_info(vuln: dict) -> dict | None:
    """Extract relevant fields from a NVD vulnerability record."""
    cve = vuln.get("cve", {})
    cve_id = cve.get("id", "")

    # Get description (English)
    descriptions = cve.get("descriptions", [])
    description = ""
    for desc in descriptions:
        if desc.get("lang") == "en":
            description = desc.get("value", "")
            break

    # Get published date
    published = cve.get("published", "")

    # Get CVSS score (try v3.1 first, then v3.0, then v2.0)
    metrics = cve.get("metrics", {})
    cvss_score = None
    cvss_severity = None

    for version in ["cvssMetricV31", "cvssMetricV30", "cvssMetricV2"]:
        if version in metrics and metrics[version]:
            cvss_data = metrics[version][0].get("cvssData", {})
            cvss_score = cvss_data.get("baseScore")
            cvss_severity = cvss_data.get("baseSeverity")
            break

    # Get references
    references = []
    for ref in cve.get("references", []):
        references.append({
            "url": ref.get("url", ""),
            "source": ref.get("source", ""),
        })

    # Get CWE (weakness type)
    weaknesses = []
    for weakness in cve.get("weaknesses", []):
        for desc in weakness.get("description", []):
            if desc.get("lang") == "en":
                weaknesses.append(desc.get("value", ""))

    return {
        "cve_id": cve_id,
        "description": description,
        "published": published,
        "last_modified": cve.get("lastModified", ""),
        "cvss_score": cvss_score,
        "cvss_severity": cvss_severity,
        "weaknesses": weaknesses,
        "references": references[:5],  # Top 5 refs
        "status": cve.get("vulnStatus", ""),
    }


def is_actually_ai_related(description: str) -> bool:
    """
    Filter out false positives. The NVD keyword search is broad,
    so we do a secondary check on the description.
    """
    description_lower = description.lower()

    # Strong AI indicators
    strong_terms = [
        "llm", "large language model", "chatbot", "prompt injection",
        "machine learning", "deep learning", "neural network",
        "ai model", "generative ai", "gpt", "transformer",
        "natural language processing", "nlp", "training data",
        "model poisoning", "adversarial", "artificial intelligence",
        "inference", "embedding", "fine-tun",
    ]

    # Weak terms that alone don't indicate AI (e.g., "model" appears in many non-AI CVEs)
    weak_terms = ["model", "training", "prediction"]

    strong_match = any(term in description_lower for term in strong_terms)

    if strong_match:
        return True

    # If only weak terms match, require at least 2
    weak_count = sum(1 for term in weak_terms if term in description_lower)
    return weak_count >= 2


def scrape_ai_cves() -> list[dict]:
    """Scrape all AI-related CVEs from NVD."""
    all_cves = []
    seen_ids = set()

    for keyword in AI_SEARCH_TERMS:
        log.info(f"Searching NVD for: '{keyword}'")
        raw_cves = fetch_all_for_keyword(keyword)

        for vuln in raw_cves:
            info = extract_cve_info(vuln)
            if info and info["cve_id"] not in seen_ids:
                # Secondary relevance filter
                if is_actually_ai_related(info["description"]):
                    seen_ids.add(info["cve_id"])
                    all_cves.append(info)

        log.info(f"  Cumulative unique AI CVEs: {len(all_cves)}")
        rate_limit_sleep(6.0)  # NVD rate limiting

    return all_cves


def normalize_cves(cves: list[dict]) -> list[dict]:
    """Convert CVE records to unified schema."""
    records = []

    severity_map = {"CRITICAL": 5, "HIGH": 4, "MEDIUM": 3, "LOW": 2, "NONE": 1}

    for cve in cves:
        severity = severity_map.get(
            (cve.get("cvss_severity") or "").upper(), None
        )

        records.append(
            make_record(
                source="nvd",
                date=cve.get("published", ""),
                event_type="vulnerability",
                title=cve["cve_id"],
                text=cve["description"],
                risk_category="security_vulnerability",
                severity=severity,
                url=f"https://nvd.nist.gov/vuln/detail/{cve['cve_id']}",
                metadata={
                    "cvss_score": cve.get("cvss_score"),
                    "cvss_severity": cve.get("cvss_severity"),
                    "weaknesses": cve.get("weaknesses", []),
                    "status": cve.get("status"),
                },
            )
        )

    return records


def main():
    log.info("=" * 60)
    log.info("SCRAPER 4: AI Security Vulnerabilities (NVD)")
    log.info("=" * 60)

    # Scrape
    cves = scrape_ai_cves()

    # Save raw
    save_json(cves, RAW_DATA_DIR / "nvd_ai_cves.json")

    # Normalize
    records = normalize_cves(cves)
    save_json(records, RAW_DATA_DIR / "nvd_unified.json")

    log.info(f"\nDone — {len(records)} AI-related CVE records saved.")
    return records


if __name__ == "__main__":
    main()
