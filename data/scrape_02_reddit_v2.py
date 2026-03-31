"""
Scraper 2: Reddit AI Safety Discussions
========================================
Source: Reddit (r/ChatGPT, r/OpenAI, r/LocalLLaMA, r/MachineLearning, r/ArtificialIntelligence)
Method: PRAW (Reddit API wrapper)
Auth: Requires Reddit API credentials (free — see .env.example)

Collects public discussions about AI safety, jailbreaks, misuse,
moderation failures, and policy debates. This is your "community
signal" layer — what real users are reporting and discussing.
"""

import time
import requests
from datetime import datetime, timezone
from urllib.parse import quote_plus

from config import get_logger, save_json, make_record, RAW_DATA_DIR

log = get_logger("scraper_reddit_light")

SUBREDDITS = [
    "ChatGPT",
    "OpenAI",
    "LocalLLaMA",
    "MachineLearning",
    "ArtificialIntelligence",
    "singularity",
    "StableDiffusion",
]

KEYWORD_GROUPS = {
    "jailbreak": [
        "jailbreak", "jailbroken", "bypass filter", "bypass safety",
        "DAN prompt", "prompt injection", "system prompt leak",
    ],
    "safety_incident": [
        "safety concern", "harmful output", "dangerous response",
        "AI generated harm", "deepfake", "misinformation",
        "hallucination dangerous", "wrong medical advice",
    ],
    "moderation": [
        "moderation", "content filter", "flagged", "refused",
        "censorship", "overblocking", "false positive",
        "safety too strict", "nerfed",
    ],
    "misuse": [
        "misuse", "abuse", "scam", "fraud", "phishing",
        "cheating AI", "academic dishonesty", "impersonation",
    ],
    "policy_debate": [
        "AI regulation", "AI safety policy", "responsible AI",
        "alignment", "AI risk", "existential risk", "AI ethics",
        "open source safety", "model release policy",
    ],
    "model_comparison": [
        "GPT vs Claude", "best model safety", "safest model",
        "model comparison", "benchmark safety", "which model is safer",
        "GPT-4 vs", "Claude vs", "Gemini vs", "Llama vs",
    ],
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ai-safety-trends-bot/1.0)"
}

REQUEST_TIMEOUT = 20
REQUEST_PAUSE_SECONDS = 1.5
MAX_TOP_COMMENTS = 10


def utc_from_epoch(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def get_json(url: str, params: dict | None = None) -> dict | None:
    try:
        resp = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code == 429:
            log.warning(f"Rate limited: {url}")
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        log.warning(f"Request failed for {url}: {e}")
        return None


def fetch_top_comments(subreddit: str, post_id: str, limit: int = MAX_TOP_COMMENTS) -> list[dict]:
    """
    Fetch top-level comments from Reddit's public JSON endpoint.
    """
    url = f"https://www.reddit.com/r/{subreddit}/comments/{post_id}.json"
    params = {
        "limit": limit,
        "sort": "top",
        "raw_json": 1,
    }

    data = get_json(url, params=params)
    if not data or not isinstance(data, list) or len(data) < 2:
        return []

    comments_listing = data[1]
    children = comments_listing.get("data", {}).get("children", [])

    results = []
    for child in children:
        if child.get("kind") != "t1":
            continue
        c = child.get("data", {})
        body = c.get("body")
        if not body:
            continue

        results.append({
            "body": body[:1000],
            "score": c.get("score"),
            "created_utc": utc_from_epoch(c.get("created_utc", 0)),
        })

        if len(results) >= limit:
            break

    return results


def search_subreddit(subreddit_name: str, query: str, limit: int = 25, sort: str = "relevance") -> list[dict]:
    """
    Search a subreddit using Reddit's public JSON search endpoint.
    """
    encoded_query = quote_plus(query)
    url = f"https://www.reddit.com/r/{subreddit_name}/search.json"

    params = {
        "q": encoded_query,
        "restrict_sr": "on",
        "sort": sort,
        "limit": limit,
        "t": "year",
        "raw_json": 1,
    }

    data = get_json(url, params=params)
    if not data:
        return []

    children = data.get("data", {}).get("children", [])
    posts = []

    for child in children:
        if child.get("kind") != "t3":
            continue

        post = child.get("data", {})
        post_id = post.get("id")
        if not post_id:
            continue

        top_comments = fetch_top_comments(subreddit_name, post_id, limit=MAX_TOP_COMMENTS)

        posts.append({
            "id": post_id,
            "subreddit": subreddit_name,
            "title": post.get("title", ""),
            "selftext": (post.get("selftext") or "")[:3000],
            "score": post.get("score"),
            "upvote_ratio": post.get("upvote_ratio"),
            "num_comments": post.get("num_comments"),
            "created_utc": utc_from_epoch(post.get("created_utc", 0)),
            "url": f"https://reddit.com{post.get('permalink', '')}",
            "link_url": post.get("url") if not post.get("is_self") else None,
            "flair": post.get("link_flair_text"),
            "top_comments": top_comments,
        })

        time.sleep(0.5)

    return posts


def scrape_all_safety_posts() -> dict[str, list[dict]]:
    all_posts = {}

    for group_name, keywords in KEYWORD_GROUPS.items():
        log.info(f"\n--- Keyword group: {group_name} ---")
        group_posts = []
        seen_ids = set()

        for keyword in keywords:
            for subreddit in SUBREDDITS:
                log.info(f"  Searching r/{subreddit} for '{keyword}'...")
                posts = search_subreddit(subreddit, keyword, limit=20)

                new_posts = [p for p in posts if p["id"] not in seen_ids]
                seen_ids.update(p["id"] for p in new_posts)
                group_posts.extend(new_posts)

                log.info(f"    Found {len(new_posts)} new posts (total: {len(group_posts)})")
                time.sleep(REQUEST_PAUSE_SECONDS)

        all_posts[group_name] = group_posts
        log.info(f"Group '{group_name}': {len(group_posts)} unique posts")

    return all_posts


def normalize_reddit_posts(all_posts: dict[str, list[dict]]) -> list[dict]:
    records = []
    seen_ids = set()

    for group_name, posts in all_posts.items():
        for post in posts:
            if post["id"] in seen_ids:
                continue
            seen_ids.add(post["id"])

            text = post["title"]
            if post["selftext"]:
                text += "\n\n" + post["selftext"]

            records.append(
                make_record(
                    source="reddit",
                    date=post["created_utc"],
                    event_type="discussion",
                    title=post["title"],
                    text=text,
                    risk_category=group_name,
                    url=post["url"],
                    metadata={
                        "subreddit": post["subreddit"],
                        "score": post["score"],
                        "upvote_ratio": post["upvote_ratio"],
                        "num_comments": post["num_comments"],
                        "flair": post["flair"],
                        "top_comments_count": len(post["top_comments"]),
                    },
                )
            )

    return records


def main():
    log.info("=" * 60)
    log.info("SCRAPER 2 LIGHT: Reddit AI Safety Discussions")
    log.info("=" * 60)

    all_posts = scrape_all_safety_posts()

    for group_name, posts in all_posts.items():
        save_json(posts, RAW_DATA_DIR / f"reddit_{group_name}.json")

    all_flat = []
    for posts in all_posts.values():
        all_flat.extend(posts)
    save_json(all_flat, RAW_DATA_DIR / "reddit_all_raw.json")

    records = normalize_reddit_posts(all_posts)
    save_json(records, RAW_DATA_DIR / "reddit_unified.json")

    log.info(f"\nDone — {len(records)} unique Reddit records saved.")
    return records


if __name__ == "__main__":
    main()