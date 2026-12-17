"""
fetch_malicious.py
Pulls malicious URLs from three live feeds:
  - OpenPhish  (phishing, single bulk download)
  - PhishStats (phishing, paginated REST API, 3s delay between requests)
  - URLhaus    (malware, single bulk CSV download)

Deduplicates across all three, saves to data/raw/malicious_urls.json.
Exposes load_malicious_urls() for use in build_dataset.py.
"""

import csv
import io
import json
import logging
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

OUTPUT_PATH = config.DATA_RAW / "malicious_urls.json"


# ── Individual feed fetchers ───────────────────────────────────────────────────

def _fetch_openphish() -> list[str]:
    """Plain text feed — one URL per line."""
    try:
        log.info("Fetching OpenPhish feed …")
        r = requests.get(config.OPENPHISH_URL, timeout=30)
        r.raise_for_status()
        urls = [line.strip() for line in r.text.splitlines()
                if line.strip().startswith("http")]
        # snapshot for the live evaluation set (src/data/build_dataset.py)
        live = config.DATA_RAW / "live" / "openphish.txt"
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text("\n".join(urls), encoding="utf-8")
        log.info("OpenPhish: %d URLs (snapshot saved to %s)", len(urls), live)
        return urls
    except Exception as e:
        log.warning("OpenPhish failed: %s", e)
        return []


def _fetch_phishstats(target: int = 50_000) -> list[str]:
    """
    Paginated REST API — 100 records per page.
    3 second delay between every request to stay under 20 req/min limit.
    Fetches pages until we hit `target` URLs or run out of data.
    """
    urls = []
    page = 1

    log.info("Fetching PhishStats (target: %d URLs, ~3s per page) …", target)

    while len(urls) < target:
        api_url = (
            f"https://api.phishstats.info/api/phishing"
            f"?_sort=-id&_size=100&_p={page}"
        )

        try:
            r = requests.get(api_url, timeout=30)
            r.raise_for_status()
            records = r.json()

            if not records:
                log.info("PhishStats: no more records at page %d", page)
                break

            batch = [rec["url"] for rec in records if rec.get("url")]
            urls.extend(batch)

            if page % 20 == 0:
                log.info("PhishStats: page %d — %d URLs so far …", page, len(urls))

            page += 1

        except Exception as e:
            log.warning("PhishStats failed at page %d: %s", page, e)
            break

        # 3 seconds per request = safely under 20/min rate limit
        time.sleep(3)

    log.info("PhishStats: %d URLs total", len(urls))
    return urls


def _fetch_urlhaus() -> list[str]:
    """
    Single bulk CSV download — online URLs only endpoint.
    Columns: id, dateadded, url, url_status, threat, tags, urlhaus_link, reporter
    """
    # Since Oct 2026 abuse.ch exports need a free Auth-Key (https://auth.abuse.ch/).
    key = os.getenv("URLHAUS_AUTH_KEY")
    if not key:
        log.warning("URLhaus skipped: set URLHAUS_AUTH_KEY (free at https://auth.abuse.ch/)")
        return []
    try:
        log.info("Fetching URLhaus feed …")
        r = requests.get("https://urlhaus.abuse.ch/downloads/csv_online/", timeout=60,
                         headers={"Auth-Key": key})
        r.raise_for_status()

        urls = []
        reader = csv.reader(io.StringIO(r.text))
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if len(row) >= 3:
                url = row[2].strip().strip('"')
                if url.startswith("http"):
                    urls.append(url)

        log.info("URLhaus: %d URLs", len(urls))
        return urls
    except Exception as e:
        log.warning("URLhaus failed: %s", e)
        return []


# ── Main fetcher ───────────────────────────────────────────────────────────────

def fetch_malicious(
    output_path: Path = OUTPUT_PATH,
    target: int = config.MALICIOUS_SAMPLE_SIZE,
) -> int:
    """
    Pull all three feeds, deduplicate, save to JSON.

    Returns
    -------
    int
        Total unique malicious URLs saved.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # fetch fast sources first
    openphish = _fetch_openphish()
    urlhaus   = _fetch_urlhaus()

    # only ask PhishStats for what we still need
    already_have      = len(set(openphish) | set(urlhaus))
    phishstats_target = max(0, target - already_have)

    if phishstats_target > 0:
        est_minutes = (phishstats_target / 100) * 3 / 60
        log.info(
            "Need %d more URLs from PhishStats — estimated %.0f minutes …",
            phishstats_target, est_minutes,
        )
        phishstats = _fetch_phishstats(target=phishstats_target)
    else:
        phishstats = []
        log.info("Already have enough URLs, skipping PhishStats")

    # deduplicate while preserving order
    seen     = set()
    combined = []
    for url in openphish + urlhaus + phishstats:
        if url not in seen:
            seen.add(url)
            combined.append(url)

    log.info(
        "Combined: %d unique URLs (OpenPhish=%d, URLhaus=%d, PhishStats=%d)",
        len(combined), len(openphish), len(urlhaus), len(phishstats),
    )

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(combined, fh)

    log.info("Saved to %s", output_path)
    return len(combined)


# ── Loader ─────────────────────────────────────────────────────────────────────

def load_malicious_urls(
    path: Path = OUTPUT_PATH,
    limit: int = config.MALICIOUS_SAMPLE_SIZE,
) -> list[str]:
    """
    Load malicious URLs from the saved JSON file.
    Caps at `limit` to keep dataset balanced with legit URLs.
    """
    with open(path, "r", encoding="utf-8") as fh:
        urls = json.load(fh)

    urls = urls[:limit]
    log.info("Loaded %d malicious URLs from cache", len(urls))
    return urls


if __name__ == "__main__":
    count = fetch_malicious()
    print(f"\nTotal unique malicious URLs fetched: {count}")
