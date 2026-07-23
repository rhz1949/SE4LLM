#!/usr/bin/env python3
"""Export a date-bounded arXiv update through the official OAI-PMH endpoint."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any


OAI_ENDPOINT = "https://oaipmh.arxiv.org/oai"
USER_AGENT = "SE4LLM-arxiv-oai-export/1.0"
OAI_NS = "http://www.openarchives.org/OAI/2.0/"
ARXIV_NS = "http://arxiv.org/OAI/arXiv/"

QUERY_GROUPS = [
    ("Q1_SE4LLM_core", "whole lifecycle", r"\bsoftware engineering\b"),
    ("Q2_requirements_engineering", "requirements engineering", r"\brequirements engineering\b"),
    ("Q3_dataset_construction", "dataset construction", r"\bdata quality\b"),
    ("Q4_development_enhancement", "development and enhancement", r"\bfine tuning\b"),
    ("Q5_model_integration", "model integration", r"\brag\b"),
    ("Q6_testing_evaluation", "testing and evaluation", r"\btesting\b"),
    ("Q7_deployment_operations", "deployment and operations", r"\bdeployment\b"),
    ("Q8_maintenance_evolution", "maintenance and evolution", r"\bmaintenance\b"),
]

CORE_PATTERNS = [
    ("large_language_model", r"\blarge language models?\b"),
    ("LLM", r"\bllm\b"),
    ("LLMs", r"\bllms\b"),
    ("foundation_model", r"\bfoundation models?\b"),
]


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def search_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", clean_text(value)).lower()
    value = re.sub(r"[^\w]+", " ", value)
    return re.sub(r"\s+", " ", value)


def http_text(params: dict[str, str], timeout: int, retries: int, retry_sleep: float) -> str:
    url = f"{OAI_ENDPOINT}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            if attempt == retries:
                raise
            time.sleep(retry_sleep * (attempt + 1))
    raise RuntimeError("unreachable")


def author_name(author: ET.Element, ns: dict[str, str]) -> str:
    parts = [
        author.findtext("a:forenames", default="", namespaces=ns),
        author.findtext("a:keyname", default="", namespaces=ns),
        author.findtext("a:suffix", default="", namespaces=ns),
    ]
    return clean_text(" ".join(filter(None, parts)))


def matching_groups(blob: str) -> tuple[list[str], list[str], list[str]]:
    cores = [name for name, pattern in CORE_PATTERNS if re.search(pattern, blob, re.I)]
    if not cores:
        return [], [], []
    query_ids = []
    phases = []
    for query_id, phase, pattern in QUERY_GROUPS:
        if re.search(pattern, blob, re.I):
            query_ids.append(query_id)
            phases.append(phase)
    return query_ids, phases, cores


def parse_page(text: str, from_date: str, to_date: str) -> tuple[list[dict[str, str]], str, int, int, int, str]:
    ns = {"o": OAI_NS, "a": ARXIV_NS}
    root = ET.fromstring(text)
    errors = root.findall("o:error", ns)
    if errors:
        raise RuntimeError("; ".join(clean_text(error.text or "") for error in errors))

    retained: list[dict[str, str]] = []
    scanned = 0
    created_in_range = 0
    updated_after_cutoff = 0
    for record in root.findall(".//o:record", ns):
        scanned += 1
        metadata = record.find("o:metadata/a:arXiv", ns)
        if metadata is None:
            continue
        created = metadata.findtext("a:created", default="", namespaces=ns)
        if not (from_date <= created <= to_date):
            continue
        created_in_range += 1
        datestamp = record.findtext("o:header/o:datestamp", default="", namespaces=ns)[:10]
        if datestamp > to_date:
            updated_after_cutoff += 1
        title = clean_text(metadata.findtext("a:title", default="", namespaces=ns))
        abstract = clean_text(metadata.findtext("a:abstract", default="", namespaces=ns))
        query_ids, phases, cores = matching_groups(search_text(f"{title} {abstract}"))
        if not query_ids:
            continue
        arxiv_id = clean_text(metadata.findtext("a:id", default="", namespaces=ns))
        authors = [author_name(author, ns) for author in metadata.findall("a:authors/a:author", ns)]
        categories = clean_text(metadata.findtext("a:categories", default="", namespaces=ns)).replace(" ", "; ")
        updated = clean_text(metadata.findtext("a:updated", default="", namespaces=ns)) or created
        retained.append(
            {
                "arxiv_id": arxiv_id,
                "query_ids": ";".join(query_ids),
                "phases": ";".join(phases),
                "core_terms": ";".join(cores),
                "title": title,
                "published": created,
                "updated": updated,
                "authors": "; ".join(filter(None, authors)),
                "categories": categories,
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
                "bibtex_url": f"https://arxiv.org/bibtex/{arxiv_id}",
            }
        )

    token_element = root.find(".//o:resumptionToken", ns)
    token = clean_text(token_element.text or "") if token_element is not None else ""
    response_date = root.findtext("o:responseDate", default="", namespaces=ns)
    return retained, token, scanned, created_in_range, updated_after_cutoff, response_date


def write_outputs(out_dir: Path, records: list[dict[str, str]], log: list[dict[str, Any]], args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "arxiv_id", "query_ids", "phases", "core_terms", "title", "published", "updated",
        "authors", "categories", "url", "pdf_url", "bibtex_url",
    ]
    with (out_dir / "arxiv_records.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    (out_dir / "arxiv_ids.txt").write_text(
        "\n".join(row["arxiv_id"] for row in records) + ("\n" if records else ""), encoding="utf-8"
    )
    (out_dir / "query_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    lines = [
        "# arXiv OAI-PMH Update Summary", "",
        f"- Updated at: {datetime.now().isoformat(timespec='seconds')}",
        f"- Harvest datestamp range: {args.from_date} to {args.harvest_until}",
        f"- Created-date range: {args.from_date} to {args.to_date}",
        "- OAI set: unrestricted", "- Metadata prefix: arXiv",
        f"- OAI pages: {len(log)}",
        f"- Scanned records (including older records updated in the window): {sum(item['scanned'] for item in log)}",
        f"- Records created in the window: {sum(item['created_in_range'] for item in log)}",
        f"- June-created records updated after June 30: {sum(item['updated_after_cutoff'] for item in log)}",
        f"- Records matching the eight phase queries: {len(records)}",
        "",
        "OAI-PMH uses repository datestamps for harvesting and exposes the latest metadata version. The exporter therefore harvests through the recorded run date, applies the June range to the metadata `created` field, and matches a local title--abstract operationalization of the existing LLM/topic blocks. Gzip-compressed raw XML pages and SHA-256 hashes of their uncompressed contents are retained for auditability.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="comments/literature_search/results/arxiv_oai")
    parser.add_argument("--from-date", default="2026-06-04")
    parser.add_argument("--to-date", default="2026-06-30")
    parser.add_argument("--harvest-until", default="2026-07-21")
    parser.add_argument("--sleep", type=float, default=3.0)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=30.0)
    args = parser.parse_args()

    params = {
        "verb": "ListRecords", "from": args.from_date, "until": args.harvest_until,
        "metadataPrefix": "arXiv",
    }
    merged: dict[str, dict[str, str]] = {}
    log: list[dict[str, Any]] = []
    raw_dir = Path(args.out) / "raw_oai"
    raw_dir.mkdir(parents=True, exist_ok=True)
    page = 0
    while True:
        page += 1
        print(f"OAI PAGE {page}")
        text = http_text(params, args.timeout, args.retries, args.retry_sleep)
        raw_path = raw_dir / f"page_{page:04d}.xml.gz"
        with gzip.open(raw_path, "wt", encoding="utf-8") as handle:
            handle.write(text)
        rows, token, scanned, created_in_range, updated_after_cutoff, response_date = parse_page(
            text, args.from_date, args.to_date
        )
        for row in rows:
            merged[row["arxiv_id"]] = row
        log.append(
            {
                "page": page,
                "response_date": response_date,
                "file": str(raw_path),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "scanned": scanned,
                "created_in_range": created_in_range,
                "updated_after_cutoff": updated_after_cutoff,
                "matched": len(rows),
            }
        )
        records = sorted(merged.values(), key=lambda row: (row["published"], row["arxiv_id"]), reverse=True)
        write_outputs(Path(args.out), records, log, args)
        if not token:
            break
        params = {"verb": "ListRecords", "resumptionToken": token}
        time.sleep(args.sleep)

    print(f"Wrote {Path(args.out) / 'arxiv_records.csv'} ({len(merged)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
