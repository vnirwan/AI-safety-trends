"""
Scraper 1: AI Incident Database (AIID)
=======================================
Source: https://incidentdatabase.ai
Method: GraphQL API (no auth required)

Collects real-world AI safety incidents with dates, descriptions,
harm types, and linked reports. This is the most structured source
of "what has gone wrong with AI in the real world."
"""

import requests
from config import get_logger, save_json, make_record, RAW_DATA_DIR, rate_limit_sleep

log = get_logger("scraper_aiid")

AIID_GRAPHQL_URL = "https://incidentdatabase.ai/api/graphql"

# ── GraphQL queries ──────────────────────────────────────────

# Query 1: Get all incidents (lightweight — ids, titles, dates)
INCIDENTS_QUERY = """
query GetIncidents($skip: Int!, $limit: Int!) {
  incidents(pagination: { skip: $skip, limit: $limit }, sort: { incident_id: ASC }) {
    incident_id
    title
    date
    description
    editor_notes
  }
}
"""

# Query 2: Get reports linked to an incident (detailed content)
REPORTS_QUERY = """
query GetReports($skip: Int!, $limit: Int!) {
  reports(pagination: { skip: $skip, limit: $limit }, sort: { report_number: ASC }) {
    report_number
    title
    url
    source_domain
    date_published
    description
    language
    tags
  }
}
"""

# Query 3: Get classifications (harm types, AI systems involved)
CLASSIFICATIONS_QUERY = """
query GetClassifications($skip: Int!, $limit: Int!) {
  classifications(pagination: { skip: $skip, limit: $limit }) {
    incident_id
    namespace
    attributes {
      short_name
      value_json
    }
  }
}
"""

def run_graphql(query: str, variables: dict) -> dict:
    """Execute a GraphQL query against AIID."""
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Origin": "https://incidentdatabase.ai",
        "Referer": "https://incidentdatabase.ai/",
    }

    resp = requests.post(
        AIID_GRAPHQL_URL,
        json={"query": query, "variables": variables},
        headers=headers,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if "errors" in data:
        log.error(f"GraphQL errors: {data['errors']}")
    return data.get("data", {})


def fetch_all_paginated(query: str, key: str, batch_size: int = 100) -> list:
    """Paginate through a GraphQL query until no more results."""
    all_results = []
    skip = 0
    while True:
        data = run_graphql(query, {"skip": skip, "limit": batch_size})
        batch = data.get(key, [])
        if not batch:
            break
        all_results.extend(batch)
        log.info(f"  Fetched {len(all_results)} {key} so far...")
        skip += batch_size
        rate_limit_sleep(0.5)
    return all_results


def scrape_incidents() -> list[dict]:
    """Fetch all incidents from AIID."""
    log.info("Fetching incidents...")
    incidents = fetch_all_paginated(INCIDENTS_QUERY, "incidents")
    log.info(f"Total incidents: {len(incidents)}")
    return incidents


def scrape_reports() -> list[dict]:
    """Fetch all reports from AIID."""
    log.info("Fetching reports...")
    reports = fetch_all_paginated(REPORTS_QUERY, "reports")
    log.info(f"Total reports: {len(reports)}")
    return reports


""" 
def scrape_classifications() -> list[dict]:
   #Fetch classifications (harm types, systems) from AIID.
    log.info("Fetching classifications...")
    classifications = fetch_all_paginated(CLASSIFICATIONS_QUERY, "classifications")
    log.info(f"Total classifications: {len(classifications)}")
    return classifications
"""

def normalize_incidents(incidents: list[dict]) -> list[dict]:
    """Convert raw AIID incidents to unified schema."""
    records = []
    for inc in incidents:
        records.append(
            make_record(
                source="aiid",
                date=inc.get("date", ""),
                event_type="incident",
                title=inc.get("title", ""),
                text=inc.get("description", ""),
                url=f"https://incidentdatabase.ai/cite/{inc.get('incident_id', '')}",
                metadata={
                    "incident_id": inc.get("incident_id"),
                    "editor_notes": inc.get("editor_notes", ""),
                },
            )
        )
    return records


def main():
    log.info("=" * 60)
    log.info("SCRAPER 1: AI Incident Database")
    log.info("=" * 60)

    # Fetch raw data
    incidents = scrape_incidents()
    reports = scrape_reports()
   # classifications = scrape_classifications()

    # Save raw
    save_json(incidents, RAW_DATA_DIR / "aiid_incidents.json")
    save_json(reports, RAW_DATA_DIR / "aiid_reports.json")
    #save_json(classifications, RAW_DATA_DIR / "aiid_classifications.json")

    # Normalize to unified schema
    records = normalize_incidents(incidents)
    save_json(records, RAW_DATA_DIR / "aiid_unified.json")

    log.info(f"Done — {len(records)} incident records saved.")
    return records


if __name__ == "__main__":
    main()
