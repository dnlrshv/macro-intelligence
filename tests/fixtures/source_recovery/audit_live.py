"""Strict offline timing audit of Q8b evidence generations (no network).

Generation 1 (`diagnoses.json`) is retained byte-for-byte immutable with its 36 original
sub-5s pre-send intervals across 32 hosts and 34 sources. Generation 2 (`diagnoses-gen2.json`)
explicitly marks those 34 generation-1 receipts superseded and supplies compliant re-probe
receipts collected with the repaired PoliteClient (>=5s host spacing from response completion,
robots.txt, <=10 requests per source in generation 2, stop-at-first-challenge).

Default CLI run audits the CURRENT active evidence set (exit 0).
Pass `--original` (or `--generation 1`) to run the strict audit against immutable generation 1 (exit 1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit

RECEIPTS = Path(__file__).with_name("diagnoses.json")
ORIGINAL_RECEIPTS = RECEIPTS
ORIGINAL_RECEIPTS_SHA256 = "fc83bc56d6ea6b1fdc934c34de27eed447c7d8b49299ff751f681bd4f998e17a"
GEN2_RECEIPTS = Path(__file__).with_name("diagnoses-gen2.json")
MAX_REQUESTS = 10


def timestamps(receipts):
    by_host = defaultdict(list)
    for report in receipts.values():
        for request in report["requests"]:
            by_host[urlsplit(request["url"]).hostname].append(datetime.fromisoformat(request["at"]))
    return {host: sorted(times) for host, times in by_host.items()}


def findings(receipts):
    result = []
    for host, times in timestamps(receipts).items():
        for left, right in pairwise(times):
            gap = (right - left).total_seconds()
            if gap < 5:
                result.append(
                    {
                        "host": host,
                        "seconds": gap,
                        "previous_at": left.isoformat(),
                        "next_at": right.isoformat(),
                    }
                )
    return sorted(result, key=lambda row: row["seconds"])


def affected_sources_and_hosts(receipts):
    by_host = defaultdict(list)
    for slug, report in receipts.items():
        for idx, request in enumerate(report["requests"]):
            host = urlsplit(request["url"]).hostname
            by_host[host].append((datetime.fromisoformat(request["at"]), slug, idx))
    sources = set()
    hosts = set()
    for host, items in by_host.items():
        items.sort(key=lambda item: item[0])
        for left, right in pairwise(items):
            if (right[0] - left[0]).total_seconds() < 5:
                hosts.add(host)
                sources.add(left[1])
                sources.add(right[1])
    return sorted(sources), sorted(hosts)


def original_receipts():
    raw = ORIGINAL_RECEIPTS.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == ORIGINAL_RECEIPTS_SHA256, f"immutable generation-1 receipts modified: {sha}"
    return json.loads(raw.decode())


def generation2_evidence():
    gen1 = original_receipts()
    gen2 = json.loads(GEN2_RECEIPTS.read_text())
    assert gen2["generation"] == 2
    prev = gen2["previous_generation"]
    assert prev["generation"] == 1
    assert prev["path"] == "diagnoses.json"
    assert prev["sha256"] == ORIGINAL_RECEIPTS_SHA256
    affected_slugs, affected_hosts = affected_sources_and_hosts(gen1)
    assert prev["sub_5s_intervals"] == len(findings(gen1)) == 36
    assert prev["affected_hosts"] == len(affected_hosts) == 32
    assert prev["affected_sources"] == len(affected_slugs) == 34
    superseded = gen2["superseded_receipts"]
    refreshed = gen2["receipts"]
    assert sorted(superseded) == sorted(refreshed) == affected_slugs
    for slug in affected_slugs:
        meta = superseded[slug]
        rep = refreshed[slug]
        orig = gen1[slug]
        assert meta["status"] == "superseded", slug
        assert meta["superseded_generation"] == 1, slug
        assert meta["superseded_by_generation"] == 2, slug
        assert meta["original_checked_at"] == orig["checked_at"], slug
        assert meta["original_requests"] == len(orig["requests"]), slug
        assert meta["original_sub_5s_findings"], slug
        assert meta["new_generation_request_budget"] == MAX_REQUESTS, slug
        assert meta["new_generation_requests_used"] == len(rep["requests"]), slug
        assert meta["budget_justification"], slug
        assert 1 <= len(rep["requests"]) <= MAX_REQUESTS, (slug, len(rep["requests"]))
        assert rep["requests"][0]["purpose"] == "robots", slug
        assert urlsplit(rep["requests"][0]["url"]).path == "/robots.txt", slug
        assert not any(r["status"] in {403, 429} for r in rep["requests"][:-1]), slug
    return gen2


def current_receipts():
    gen1 = original_receipts()
    gen2 = generation2_evidence()
    return {**gen1, **gen2["receipts"]}


def assert_strict_pacing(receipts):
    for host, times in timestamps(receipts).items():
        assert all((right - left).total_seconds() >= 5 for left, right in pairwise(times)), host


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original",
        action="store_true",
        help="Audit immutable generation-1 receipts (diagnoses.json) instead of current evidence.",
    )
    parser.add_argument(
        "--generation",
        type=int,
        choices=(1, 2),
        default=2,
        help="Evidence generation to audit (1 = original immutable, 2 = current active).",
    )
    args = parser.parse_args()
    if args.original or args.generation == 1:
        orig = original_receipts()
        orig_findings = findings(orig)
        print(
            json.dumps(
                {
                    "ok": not orig_findings,
                    "generation": 1,
                    "sha256": ORIGINAL_RECEIPTS_SHA256,
                    "pre_send_timestamp_findings": orig_findings,
                },
                indent=2,
            )
        )
        assert_strict_pacing(orig)
    else:
        orig = original_receipts()
        gen2 = generation2_evidence()
        current = current_receipts()
        current_findings = findings(current)
        orig_findings = findings(orig)
        print(
            json.dumps(
                {
                    "ok": not current_findings,
                    "active_generation": 2,
                    "current_sources": len(current),
                    "current_requests": sum(len(r["requests"]) for r in current.values()),
                    "generation_2_refreshed_sources": len(gen2["receipts"]),
                    "generation_2_requests": sum(
                        len(r["requests"]) for r in gen2["receipts"].values()
                    ),
                    "pre_send_timestamp_findings": current_findings,
                    "retained_original_generation_1_audit": {
                        "ok": not orig_findings,
                        "path": "diagnoses.json",
                        "sha256": ORIGINAL_RECEIPTS_SHA256,
                        "superseded_sources": len(gen2["superseded_receipts"]),
                        "pre_send_timestamp_findings_count": len(orig_findings),
                        "worst_seconds": orig_findings[0]["seconds"] if orig_findings else None,
                    },
                },
                indent=2,
            )
        )
        assert_strict_pacing(gen2["receipts"])
        assert_strict_pacing(current)
