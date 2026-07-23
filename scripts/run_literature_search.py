#!/usr/bin/env python3
"""Run a reproducible literature-search demo for SE4LLM.

The script uses only public API endpoints and the Python standard library.
It intentionally does not scrape ACM DL, IEEE Xplore, Scopus, Web of Science,
or Google Scholar. Exact query strings for those platforms are generated from
the same query configuration and should be run manually.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any


SOURCES = ("openalex", "crossref", "semantic_scholar", "arxiv", "dblp")
DEFAULT_FIELDS = (
    "title,year,venue,authors,url,externalIds,citationCount,abstract"
)
USER_AGENT = "SE4LLM-literature-search-demo/1.0"


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def http_json(url: str, params: dict[str, Any], timeout: int) -> dict[str, Any]:
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def http_text(url: str, params: dict[str, Any], timeout: int) -> str:
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def normalize_title(title: str) -> str:
    title = title.lower()
    title = re.sub(r"[^a-z0-9]+", " ", title)
    return re.sub(r"\s+", " ", title).strip()


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    doi = doi.lower().strip()
    doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
    return doi


def dedupe_key(item: dict[str, Any]) -> str:
    doi = normalize_doi(item.get("doi"))
    if doi:
        return f"doi:{doi}"
    title = normalize_title(item.get("title") or "")
    if title:
        return f"title:{title}"
    return f"{item.get('source')}:{item.get('source_id')}"


def year_in_range(year: int | None, start_year: int, end_year: int) -> bool:
    if year is None:
        return True
    return start_year <= year <= end_year


def as_year(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def first_date_part(message: dict[str, Any]) -> int | None:
    for key in ("published-print", "published-online", "issued", "created"):
        parts = ((message.get(key) or {}).get("date-parts") or [])
        if parts and parts[0]:
            return as_year(parts[0][0])
    return None


def query_openalex(q: str, cfg: dict[str, Any], limit: int, timeout: int) -> list[dict[str, Any]]:
    date_range = cfg["metadata"]["date_range"]
    params: dict[str, Any] = {
        "search": q,
        "filter": f"from_publication_date:{date_range['from']},to_publication_date:{date_range['to']}",
        "per-page": min(limit, 200),
    }
    mailto = os.environ.get("LITSEARCH_MAILTO")
    if mailto:
        params["mailto"] = mailto
    data = http_json("https://api.openalex.org/works", params, timeout)
    total_estimate = ((data.get("meta") or {}).get("count"))
    rows = []
    for work in data.get("results", []):
        loc = work.get("primary_location") or {}
        src = loc.get("source") or {}
        rows.append(
            {
                "source": "openalex",
                "source_id": work.get("id", ""),
                "title": work.get("display_name") or "",
                "year": work.get("publication_year"),
                "venue": src.get("display_name", ""),
                "doi": normalize_doi(work.get("doi")),
                "url": work.get("id", ""),
                "citation_count": work.get("cited_by_count"),
                "source_total_estimate": total_estimate,
            }
        )
    return rows


def query_crossref(q: str, cfg: dict[str, Any], limit: int, timeout: int) -> list[dict[str, Any]]:
    date_range = cfg["metadata"]["date_range"]
    params = {
        "query.bibliographic": q,
        "filter": f"from-pub-date:{date_range['from']},until-pub-date:{date_range['to']}",
        "rows": min(limit, 1000),
    }
    mailto = os.environ.get("LITSEARCH_MAILTO")
    if mailto:
        params["mailto"] = mailto
    data = http_json("https://api.crossref.org/works", params, timeout)
    total_estimate = ((data.get("message") or {}).get("total-results"))
    rows = []
    for item in (data.get("message") or {}).get("items", []):
        title = " ".join(item.get("title") or [])
        rows.append(
            {
                "source": "crossref",
                "source_id": item.get("DOI", ""),
                "title": title,
                "year": first_date_part(item),
                "venue": "; ".join(item.get("container-title") or []),
                "doi": normalize_doi(item.get("DOI")),
                "url": item.get("URL", ""),
                "citation_count": item.get("is-referenced-by-count"),
                "source_total_estimate": total_estimate,
            }
        )
    return rows


def query_semantic_scholar(q: str, cfg: dict[str, Any], limit: int, timeout: int) -> list[dict[str, Any]]:
    start_year = cfg["metadata"]["date_range"]["from"][:4]
    end_year = cfg["metadata"]["date_range"]["to"][:4]
    params = {
        "query": q,
        "year": f"{start_year}-{end_year}",
        "limit": min(limit, 100),
        "fields": DEFAULT_FIELDS,
    }
    data = http_json("https://api.semanticscholar.org/graph/v1/paper/search", params, timeout)
    total_estimate = data.get("total")
    rows = []
    for paper in data.get("data", []):
        external = paper.get("externalIds") or {}
        rows.append(
            {
                "source": "semantic_scholar",
                "source_id": paper.get("paperId", ""),
                "title": paper.get("title") or "",
                "year": paper.get("year"),
                "venue": paper.get("venue", ""),
                "doi": normalize_doi(external.get("DOI")),
                "url": paper.get("url", ""),
                "citation_count": paper.get("citationCount"),
                "source_total_estimate": total_estimate,
            }
        )
    return rows


def arxiv_query_string(q: str, cfg: dict[str, Any]) -> str:
    # The arXiv search parser is stricter than general bibliographic search.
    # We keep the same terms but add the submittedDate range.
    start = cfg["metadata"]["date_range"]["from"].replace("-", "") + "0000"
    end = cfg["metadata"]["date_range"]["to"].replace("-", "") + "2359"
    compact = q.replace('"large language models"', '"large language model"')
    return f"({compact}) AND submittedDate:[{start} TO {end}]"


def query_arxiv(q: str, cfg: dict[str, Any], limit: int, timeout: int) -> list[dict[str, Any]]:
    params = {
        "search_query": arxiv_query_string(q, cfg),
        "start": 0,
        "max_results": min(limit, 100),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    text = http_text("https://export.arxiv.org/api/query", params, timeout)
    ns = {"a": "http://www.w3.org/2005/Atom", "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}
    root = ET.fromstring(text)
    total_estimate = as_year(root.findtext("opensearch:totalResults", default="", namespaces=ns))
    rows = []
    for entry in root.findall("a:entry", ns):
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", default="", namespaces=ns) or "")).strip()
        published = entry.findtext("a:published", default="", namespaces=ns) or ""
        year = as_year(published[:4])
        arxiv_id = entry.findtext("a:id", default="", namespaces=ns) or ""
        categories = ";".join(
            sorted(
                filter(
                    None,
                    (category.get("term", "") for category in entry.findall("a:category", ns)),
                )
            )
        )
        rows.append(
            {
                "source": "arxiv",
                "source_id": arxiv_id.rsplit("/", 1)[-1],
                "title": title,
                "year": year,
                "venue": "arXiv",
                "doi": "",
                "url": arxiv_id,
                "citation_count": "",
                "categories": categories,
                "source_total_estimate": total_estimate,
            }
        )
    return rows


def query_dblp(q: str, cfg: dict[str, Any], limit: int, timeout: int) -> list[dict[str, Any]]:
    start_year = int(cfg["metadata"]["date_range"]["from"][:4])
    end_year = int(cfg["metadata"]["date_range"]["to"][:4])
    params = {"q": q, "format": "json", "h": min(limit, 1000)}
    data = http_json("https://dblp.org/search/publ/api", params, timeout)
    hits_obj = ((data.get("result") or {}).get("hits") or {})
    hits = hits_obj.get("hit") or []
    total_estimate = as_year(hits_obj.get("@total"))
    rows = []
    for hit in hits:
        info = hit.get("info") or {}
        year = as_year(info.get("year"))
        if not year_in_range(year, start_year, end_year):
            continue
        rows.append(
            {
                "source": "dblp",
                "source_id": info.get("key", ""),
                "title": info.get("title", ""),
                "year": year,
                "venue": info.get("venue", ""),
                "doi": normalize_doi(info.get("doi")),
                "url": info.get("url", ""),
                "citation_count": "",
                "source_total_estimate": total_estimate,
            }
        )
    return rows


QUERY_FUNCS = {
    "openalex": query_openalex,
    "crossref": query_crossref,
    "semantic_scholar": query_semantic_scholar,
    "arxiv": query_arxiv,
    "dblp": query_dblp,
}


def build_manual_queries(cfg: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for group in cfg["query_groups"]:
        manual = group["manual_query"]
        for db in cfg.get("manual_database_queries", []):
            rows.append(
                {
                    "query_id": group["id"],
                    "phase": group["phase"],
                    "database": db["database"],
                    "scope": db["scope"],
                    "query": db["query_template"].replace("{manual_query}", manual),
                    "filters": db["filters"],
                }
            )
    return rows


def write_manual_queries(out_dir: Path, cfg: dict[str, Any]) -> None:
    rows = build_manual_queries(cfg)
    path = out_dir / "manual_database_queries.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "phase", "database", "scope", "query", "filters"])
        writer.writeheader()
        writer.writerows(rows)


def dry_run_urls(out_dir: Path, cfg: dict[str, Any], sources: list[str], limit: int) -> None:
    lines = ["query_id\tsource\turl"]
    for group in cfg["query_groups"]:
        q = group["api_query"]
        for source in sources:
            if source == "openalex":
                params = {
                    "search": q,
                    "filter": f"from_publication_date:{cfg['metadata']['date_range']['from']},to_publication_date:{cfg['metadata']['date_range']['to']}",
                    "per-page": min(limit, 200),
                }
                url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
            elif source == "crossref":
                params = {
                    "query.bibliographic": q,
                    "filter": f"from-pub-date:{cfg['metadata']['date_range']['from']},until-pub-date:{cfg['metadata']['date_range']['to']}",
                    "rows": min(limit, 1000),
                }
                url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
            elif source == "semantic_scholar":
                params = {
                    "query": q,
                    "year": f"{cfg['metadata']['date_range']['from'][:4]}-{cfg['metadata']['date_range']['to'][:4]}",
                    "limit": min(limit, 100),
                    "fields": DEFAULT_FIELDS,
                }
                url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
            elif source == "arxiv":
                params = {"search_query": arxiv_query_string(q, cfg), "start": 0, "max_results": min(limit, 100)}
                url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
            elif source == "dblp":
                params = {"q": q, "format": "json", "h": min(limit, 1000)}
                url = "https://dblp.org/search/publ/api?" + urllib.parse.urlencode(params)
            else:
                continue
            lines.append(f"{group['id']}\t{source}\t{url}")
    (out_dir / "dry_run_urls.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "query_ids",
        "phases",
        "sources",
        "title",
        "year",
        "venue",
        "doi",
        "url",
        "citation_count",
        "source_ids",
        "categories",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for item in rows:
        key = dedupe_key(item)
        current = merged.get(key)
        if current is None:
            merged[key] = {
                "query_ids": set([item.get("query_id", "")]),
                "phases": set([item.get("phase", "")]),
                "sources": set([item.get("source", "")]),
                "title": item.get("title", ""),
                "year": item.get("year", ""),
                "venue": item.get("venue", ""),
                "doi": item.get("doi", ""),
                "url": item.get("url", ""),
                "citation_count": item.get("citation_count", ""),
                "source_ids": set([item.get("source_id", "")]),
                "categories": set(filter(None, str(item.get("categories", "")).split(";"))),
            }
            continue
        current["query_ids"].add(item.get("query_id", ""))
        current["phases"].add(item.get("phase", ""))
        current["sources"].add(item.get("source", ""))
        current["source_ids"].add(item.get("source_id", ""))
        current["categories"].update(filter(None, str(item.get("categories", "")).split(";")))
        if not current.get("doi") and item.get("doi"):
            current["doi"] = item.get("doi")
        if not current.get("url") and item.get("url"):
            current["url"] = item.get("url")
        if not current.get("venue") and item.get("venue"):
            current["venue"] = item.get("venue")
        if not current.get("citation_count") and item.get("citation_count") not in ("", None):
            current["citation_count"] = item.get("citation_count")
    out = []
    for row in merged.values():
        row["query_ids"] = ";".join(sorted(filter(None, row["query_ids"])))
        row["phases"] = ";".join(sorted(filter(None, row["phases"])))
        row["sources"] = ";".join(sorted(filter(None, row["sources"])))
        row["source_ids"] = ";".join(sorted(filter(None, row["source_ids"])))
        row["categories"] = ";".join(sorted(filter(None, row["categories"])))
        out.append(row)
    out.sort(key=lambda r: (str(r.get("year") or ""), r.get("title") or ""), reverse=True)
    return out


def write_summary(out_dir: Path, cfg: dict[str, Any], raw_rows: list[dict[str, Any]], deduped_rows: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    by_source: dict[str, int] = {}
    by_query: dict[str, int] = {}
    matched_estimates: dict[str, dict[str, int]] = {}
    for row in raw_rows:
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1
        by_query[row["query_id"]] = by_query.get(row["query_id"], 0) + 1
        estimate = row.get("source_total_estimate")
        if isinstance(estimate, int):
            matched_estimates.setdefault(row["query_id"], {})[row["source"]] = estimate
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "date_range": cfg["metadata"]["date_range"],
        "raw_records": len(raw_rows),
        "deduplicated_records": len(deduped_rows),
        "counts_by_source": by_source,
        "counts_by_query": by_query,
        "matched_record_estimates_by_query_source": matched_estimates,
        "errors": errors,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Literature Search Summary",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Date range: {summary['date_range']['from']} to {summary['date_range']['to']}",
        f"- Raw API records: {summary['raw_records']}",
        f"- Deduplicated records: {summary['deduplicated_records']}",
        "",
        "## Counts by Source",
    ]
    for source, count in sorted(by_source.items()):
        lines.append(f"- {source}: {count}")
    lines.extend(["", "## Counts by Query"])
    for query_id, count in sorted(by_query.items()):
        phase = next((q["phase"] for q in cfg["query_groups"] if q["id"] == query_id), "")
        lines.append(f"- {query_id} ({phase}): {count}")
    if matched_estimates:
        lines.extend(["", "## Matched Record Estimates by Query and Source"])
        for query_id, source_counts in sorted(matched_estimates.items()):
            parts = ", ".join(f"{source}: {count}" for source, count in sorted(source_counts.items()))
            lines.append(f"- {query_id}: {parts}")
    if errors:
        lines.extend(["", "## API Errors"])
        for err in errors:
            lines.append(f"- {err['query_id']} / {err['source']}: {err['error']}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="comments/literature_search/queries.json")
    parser.add_argument("--out", default="comments/literature_search/results")
    parser.add_argument("--sources", default=",".join(SOURCES), help=f"Comma-separated subset of: {','.join(SOURCES)}")
    parser.add_argument("--max-per-query", type=int, default=50)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--from-date", help="Override the query configuration start date (YYYY-MM-DD).")
    parser.add_argument("--to-date", help="Override the query configuration end date (YYYY-MM-DD).")
    parser.add_argument("--dry-run", action="store_true", help="Write generated API URLs and manual query CSV without calling the network.")
    args = parser.parse_args()

    cfg = load_config(Path(args.queries))
    if args.from_date:
        cfg["metadata"]["date_range"]["from"] = args.from_date
    if args.to_date:
        cfg["metadata"]["date_range"]["to"] = args.to_date
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    unknown = [s for s in sources if s not in SOURCES]
    if unknown:
        print(f"Unknown sources: {', '.join(unknown)}", file=sys.stderr)
        return 2

    write_manual_queries(out_dir, cfg)
    if args.dry_run:
        dry_run_urls(out_dir, cfg, sources, args.max_per_query)
        print(f"Dry run complete. Wrote {out_dir / 'dry_run_urls.tsv'} and manual_database_queries.csv")
        return 0

    raw_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for group in cfg["query_groups"]:
        for source in sources:
            func = QUERY_FUNCS[source]
            try:
                items = func(group["api_query"], cfg, args.max_per_query, args.timeout)
                for item in items:
                    item["query_id"] = group["id"]
                    item["phase"] = group["phase"]
                raw_rows.extend(items)
                print(f"{group['id']} / {source}: {len(items)}")
            except Exception as exc:  # noqa: BLE001 - report API failures, continue other sources.
                msg = f"{type(exc).__name__}: {exc}"
                errors.append({"query_id": group["id"], "source": source, "error": msg})
                print(f"ERROR {group['id']} / {source}: {msg}", file=sys.stderr)
            time.sleep(args.sleep)

    (out_dir / "raw_results.json").write_text(json.dumps(raw_rows, indent=2), encoding="utf-8")
    deduped_rows = dedupe(raw_rows)
    write_csv(out_dir / "deduped_results.csv", deduped_rows)
    write_summary(out_dir, cfg, raw_rows, deduped_rows, errors)
    print(f"Wrote {out_dir / 'deduped_results.csv'}")
    print(f"Wrote {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
