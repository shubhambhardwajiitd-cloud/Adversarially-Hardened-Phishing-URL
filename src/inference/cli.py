"""
Score URLs from the command line.

    py -3.14 -m src.inference.cli "paypal-verify.tk/login" google.com
    py -3.14 -m src.inference.cli --file urls.txt --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config
from src.inference.predictor import PhishingDetector


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="*")
    ap.add_argument("--file", type=Path, help="one URL per line")
    ap.add_argument("--artifacts", type=Path, default=config.ARTIFACTS_DIR)
    ap.add_argument("--json", action="store_true", help="print JSON lines")
    args = ap.parse_args(argv)

    urls = list(args.urls)
    if args.file:
        urls += [l.strip() for l in args.file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not urls:
        ap.error("no URLs given")

    det = PhishingDetector(args.artifacts)
    verdicts, _, _ = det.score(urls)
    for v in verdicts:
        if args.json:
            print(json.dumps(v.to_dict()))
            continue
        sub = f" -> {v.subclass} ({v.subclass_confidence:.0%})" if v.subclass else ""
        print(f"{v.verdict:<9} p={v.malicious_probability:.3f} [{v.risk_level}]{sub}  {v.url}")
        for s in v.signals:
            print(f"            - {s['description']} ({s['feature']}={s['value']:g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
