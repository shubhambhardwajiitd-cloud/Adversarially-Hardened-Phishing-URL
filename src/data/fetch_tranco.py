"""
fetch_tranco.py
Downloads the latest Tranco top-1M list and saves it to data/raw/tranco_1m.csv.
Safe to re-run weekly — overwrites previous file.
"""

import io
import logging
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def fetch_tranco(output_path: Path = config.DATA_RAW / "tranco_1m.csv") -> int:
    """
    Download and unzip the Tranco CSV.

    Returns
    -------
    int
        Number of domains saved.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("Downloading Tranco list from %s", config.TRANCO_URL)
    response = requests.get(config.TRANCO_URL, timeout=120, stream=True)
    response.raise_for_status()

    log.info("Unzipping …")
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        # The archive always contains a single CSV named top-1m.csv
        csv_name = zf.namelist()[0]
        content = zf.read(csv_name).decode("utf-8")

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(content)

    line_count = content.strip().count("\n") + 1
    log.info("Saved %d Tranco entries to %s", line_count, output_path)
    return line_count


def load_tranco_domains(
    path: Path = config.DATA_RAW / "tranco_1m.csv",
    top_n: int | None = None,
) -> set[str]:
    """
    Load Tranco domains into a set for O(1) lookup.

    Parameters
    ----------
    top_n : int | None
        If given, only load the first top_n ranks (e.g. 100_000 for faster startup).
    """
    domains: set[str] = set()
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if top_n and i >= top_n:
                break
            parts = line.strip().split(",")
            if len(parts) >= 2:
                domains.add(parts[1].strip().lower())

    log.info("Loaded %d Tranco domains", len(domains))
    return domains


def load_tranco_ranked(path: Path = config.DATA_RAW / "tranco_1m.csv") -> list[str]:
    """Tranco domains in rank order (rank 1 first)."""
    out: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                out.append(parts[1].strip().lower())
    return out


def load_tranco_urls(
    path: Path = config.DATA_RAW / "tranco_1m.csv",
    sample: int = config.LEGIT_SAMPLE_SIZE,
) -> list[str]:
    """
    Return a flat list of https://<domain> URLs from the top of the Tranco list,
    capped at `sample` entries.
    """
    urls: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= sample:
                break
            parts = line.strip().split(",")
            if len(parts) >= 2:
                domain = parts[1].strip().lower()
                urls.append(f"https://{domain}/")

    log.info("Loaded %d legitimate URLs from Tranco", len(urls))
    return urls


if __name__ == "__main__":
    count = fetch_tranco()
    print(f"Fetched {count} Tranco entries.")
