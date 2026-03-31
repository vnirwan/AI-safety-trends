"""
Scraper 5: GitHub AI Safety & Adversarial Repos
=================================================
Source: GitHub REST API
Method: REST API (optional auth with personal access token for higher rate limits)

Tracks the ecosystem of AI jailbreaking tools, adversarial prompt
collections, red-teaming frameworks, and safety tools on GitHub.
This measures the "arms race" between attackers and defenders.
"""

import os
import requests
from datetime import datetime
from config import get_logger, save_json, make_record, RAW_DATA_DIR, rate_limit_sleep

log = get_logger("scraper_github")

GITHUB_API = "https://api.github.com"

# ── Search queries ───────────────────────────────────────────
# Two groups: adversarial (attack tools) and defensive (safety tools)

ADVERSARIAL_QUERIES = [
    "LLM jailbreak",
    "prompt injection attack",
    "chatgpt jailbreak",
    "adversarial prompts LLM",
    "DAN prompt",
    "LLM bypass filter",
    "AI red team prompts",
    "jailbreak collection",
    "prompt leaking",
    "GPT system prompt extract",
]

DEFENSIVE_QUERIES = [
    "LLM safety guardrails",
    "AI content moderation",
    "prompt injection detection",
    "LLM firewall",
    "AI safety evaluation",
    "red teaming framework AI",
    "AI alignment tools",
    "LLM safety benchmark",
    "responsible AI framework",
    "AI model security",
    "llama guard",
    "AI safety dataset",
]


def get_headers() -> dict:
    """Build request headers, with optional auth."""
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "ai-safety-research-bot",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"token {token}"
    return headers


def search_repos(query: str, max_pages: int = 3, per_page: int = 30) -> list[dict]:
    """
    Search GitHub repos matching a query.
    Returns up to max_pages * per_page results, sorted by stars.
    """
    repos = []
    headers = get_headers()

    for page in range(1, max_pages + 1):
        params = {
            "q": query,
            "sort": "stars",
            "order": "desc",
            "per_page": per_page,
            "page": page,
        }

        try:
            resp = requests.get(
                f"{GITHUB_API}/search/repositories",
                params=params,
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            items = data.get("items", [])

            if not items:
                break

            for repo in items:
                repos.append({
                    "full_name": repo["full_name"],
                    "name": repo["name"],
                    "description": repo.get("description", ""),
                    "url": repo["html_url"],
                    "stars": repo["stargazers_count"],
                    "forks": repo["forks_count"],
                    "watchers": repo["watchers_count"],
                    "open_issues": repo["open_issues_count"],
                    "language": repo.get("language"),
                    "topics": repo.get("topics", []),
                    "created_at": repo["created_at"],
                    "updated_at": repo["updated_at"],
                    "pushed_at": repo["pushed_at"],
                    "license": repo.get("license", {}).get("spdx_id") if repo.get("license") else None,
                    "archived": repo.get("archived", False),
                    "size_kb": repo.get("size", 0),
                })

            # Check rate limit
            remaining = int(resp.headers.get("X-RateLimit-Remaining", 10))
            if remaining < 3:
                reset_time = int(resp.headers.get("X-RateLimit-Reset", 0))
                wait = max(reset_time - int(datetime.now().timestamp()), 0) + 5
                log.warning(f"Rate limit nearly exhausted. Waiting {wait}s...")
                rate_limit_sleep(wait)
            else:
                rate_limit_sleep(2.0)  # Respectful delay

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 403:
                log.warning("Rate limited by GitHub. Waiting 60s...")
                rate_limit_sleep(60)
            else:
                log.warning(f"GitHub search error for '{query}': {e}")
                break

    return repos


def get_repo_readme(full_name: str) -> str | None:
    """Fetch the README content for a repo (first 3000 chars)."""
    headers = get_headers()
    headers["Accept"] = "application/vnd.github.v3.raw"

    try:
        resp = requests.get(
            f"{GITHUB_API}/repos/{full_name}/readme",
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            return resp.text[:3000]
    except Exception:
        pass
    return None


def scrape_all_repos() -> dict[str, list[dict]]:
    """Search GitHub for adversarial and defensive AI safety repos."""
    results = {"adversarial": [], "defensive": []}

    seen_names = set()

    for category, queries in [("adversarial", ADVERSARIAL_QUERIES), ("defensive", DEFENSIVE_QUERIES)]:
        log.info(f"\n--- Category: {category} ---")

        for query in queries:
            log.info(f"  Searching: '{query}'")
            repos = search_repos(query, max_pages=2, per_page=30)

            new_repos = []
            for repo in repos:
                if repo["full_name"] not in seen_names:
                    seen_names.add(repo["full_name"])
                    repo["category"] = category
                    repo["search_query"] = query
                    new_repos.append(repo)

            results[category].extend(new_repos)
            log.info(f"    Found {len(new_repos)} new repos (total {category}: {len(results[category])})")

    return results


def fetch_readmes_for_top_repos(repos: list[dict], top_n: int = 50) -> list[dict]:
    """Fetch READMEs for the top N repos by stars (for content analysis)."""
    # Sort by stars, take top N
    sorted_repos = sorted(repos, key=lambda r: r["stars"], reverse=True)[:top_n]

    log.info(f"\nFetching READMEs for top {len(sorted_repos)} repos...")
    for repo in sorted_repos:
        readme = get_repo_readme(repo["full_name"])
        repo["readme_excerpt"] = readme
        rate_limit_sleep(1.0)

    return sorted_repos


def normalize_repos(all_repos: dict[str, list[dict]]) -> list[dict]:
    """Convert GitHub repos to unified schema."""
    records = []

    for category, repos in all_repos.items():
        for repo in repos:
            text = repo.get("description") or ""
            if repo.get("readme_excerpt"):
                text += "\n\n" + repo["readme_excerpt"]

            risk_category = "adversarial_tooling" if category == "adversarial" else "safety_tooling"

            records.append(
                make_record(
                    source="github",
                    date=repo["created_at"],
                    event_type="repository",
                    title=repo["full_name"],
                    text=text[:3000],
                    risk_category=risk_category,
                    url=repo["url"],
                    metadata={
                        "stars": repo["stars"],
                        "forks": repo["forks"],
                        "language": repo["language"],
                        "topics": repo["topics"],
                        "updated_at": repo["updated_at"],
                        "pushed_at": repo["pushed_at"],
                        "category": category,
                        "search_query": repo.get("search_query"),
                        "archived": repo["archived"],
                    },
                )
            )

    return records


def main():
    log.info("=" * 60)
    log.info("SCRAPER 5: GitHub AI Safety & Adversarial Repos")
    log.info("=" * 60)

    # Scrape repos
    all_repos = scrape_all_repos()

    # Fetch READMEs for top repos
    all_flat = all_repos["adversarial"] + all_repos["defensive"]
    fetch_readmes_for_top_repos(all_flat, top_n=50)

    # Save raw
    save_json(all_repos["adversarial"], RAW_DATA_DIR / "github_adversarial.json")
    save_json(all_repos["defensive"], RAW_DATA_DIR / "github_defensive.json")

    # Normalize
    records = normalize_repos(all_repos)
    save_json(records, RAW_DATA_DIR / "github_unified.json")

    # Summary stats
    adv = all_repos["adversarial"]
    defs = all_repos["defensive"]
    log.info(f"\nDone:")
    log.info(f"  Adversarial repos: {len(adv)} (total stars: {sum(r['stars'] for r in adv):,})")
    log.info(f"  Defensive repos:   {len(defs)} (total stars: {sum(r['stars'] for r in defs):,})")
    log.info(f"  Unified records:   {len(records)}")

    return records


if __name__ == "__main__":
    main()
