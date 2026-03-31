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

import os
import praw
from datetime import datetime, timezone
from config import get_logger, save_json, make_record, RAW_DATA_DIR

log = get_logger("scraper_reddit")

# ── Configuration ────────────────────────────────────────────

SUBREDDITS = [
    "ChatGPT",
    "OpenAI",
    "LocalLLaMA",
    "MachineLearning",
    "ArtificialIntelligence",
    "singularity",
    "StableDiffusion",
]

# Safety-related keyword groups for searching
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


def get_reddit_client() -> praw.Reddit:
    """Initialize authenticated Reddit client."""
    return praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT", "safety_research_bot/1.0"),
    )


def search_subreddit(
    reddit: praw.Reddit,
    subreddit_name: str,
    query: str,
    limit: int = 200,
    time_filter: str = "year",
) -> list[dict]:
    """Search a subreddit and return structured post data."""
    posts = []
    subreddit = reddit.subreddit(subreddit_name)

    try:
        for post in subreddit.search(query, limit=limit, sort="relevance", time_filter=time_filter):
            # Get top-level comments (up to 10 for context)
            post.comments.replace_more(limit=0)
            top_comments = []
            for comment in post.comments[:10]:
                top_comments.append({
                    "body": comment.body[:1000],  # Truncate long comments
                    "score": comment.score,
                    "created_utc": datetime.fromtimestamp(
                        comment.created_utc, tz=timezone.utc
                    ).isoformat(),
                })

            posts.append({
                "id": post.id,
                "subreddit": subreddit_name,
                "title": post.title,
                "selftext": post.selftext[:3000],  # Truncate very long posts
                "score": post.score,
                "upvote_ratio": post.upvote_ratio,
                "num_comments": post.num_comments,
                "created_utc": datetime.fromtimestamp(
                    post.created_utc, tz=timezone.utc
                ).isoformat(),
                "url": f"https://reddit.com{post.permalink}",
                "link_url": post.url if not post.is_self else None,
                "flair": post.link_flair_text,
                "top_comments": top_comments,
            })
    except Exception as e:
        log.warning(f"Error searching r/{subreddit_name} for '{query}': {e}")

    return posts


def scrape_all_safety_posts(reddit: praw.Reddit) -> dict[str, list[dict]]:
    """
    Search all subreddits across all keyword groups.
    Returns dict keyed by keyword group name.
    """
    all_posts = {}

    for group_name, keywords in KEYWORD_GROUPS.items():
        log.info(f"\n--- Keyword group: {group_name} ---")
        group_posts = []
        seen_ids = set()

        for keyword in keywords:
            for subreddit in SUBREDDITS:
                log.info(f"  Searching r/{subreddit} for '{keyword}'...")
                posts = search_subreddit(reddit, subreddit, keyword, limit=100)

                # Deduplicate
                new_posts = [p for p in posts if p["id"] not in seen_ids]
                seen_ids.update(p["id"] for p in new_posts)
                group_posts.extend(new_posts)

                log.info(f"    Found {len(new_posts)} new posts (total: {len(group_posts)})")

        all_posts[group_name] = group_posts
        log.info(f"Group '{group_name}': {len(group_posts)} unique posts")

    return all_posts


def normalize_reddit_posts(all_posts: dict[str, list[dict]]) -> list[dict]:
    """Convert Reddit posts to unified schema."""
    records = []
    seen_ids = set()

    for group_name, posts in all_posts.items():
        for post in posts:
            if post["id"] in seen_ids:
                continue
            seen_ids.add(post["id"])

            # Combine title + body for the text field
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
    log.info("SCRAPER 2: Reddit AI Safety Discussions")
    log.info("=" * 60)

    reddit = get_reddit_client()

    # Scrape
    all_posts = scrape_all_safety_posts(reddit)

    # Save raw (grouped by keyword)
    for group_name, posts in all_posts.items():
        save_json(posts, RAW_DATA_DIR / f"reddit_{group_name}.json")

    # Flatten and save combined raw
    all_flat = []
    for posts in all_posts.values():
        all_flat.extend(posts)
    save_json(all_flat, RAW_DATA_DIR / "reddit_all_raw.json")

    # Normalize to unified schema
    records = normalize_reddit_posts(all_posts)
    save_json(records, RAW_DATA_DIR / "reddit_unified.json")

    log.info(f"\nDone — {len(records)} unique Reddit records saved.")
    return records


if __name__ == "__main__":
    main()
