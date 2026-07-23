#!/usr/bin/env python3
"""Filter existing literature-search candidates into a reproducible shortlist.

This script does not query external services. It consumes already exported
OpenAlex/Crossref/DBLP/arXiv CSV files, deduplicates records, applies explicit
title/category/venue rules, ranks the remaining candidates, and reports how many
active cited scholarly references are retained.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


LLM_PATTERNS = [
    r"\blarge language models?\b",
    r"\bllms?\b",
    r"\bfoundation models?\b",
    r"\bgpt-?\d*\b",
    r"\bchatgpt\b",
    r"\bcodex\b",
    r"\bllama\b",
    r"\bqwen\b",
    r"\bdeepseek\b",
    r"\bmistral\b",
]

PHASE_PATTERNS = {
    "whole lifecycle": [
        r"\bsoftware engineering\b",
        r"\bsoftware development\b",
        r"\bsoftware lifecycle\b",
        r"\bsoftware systems?\b",
        r"\bcode\b",
        r"\bprogram",
        r"\bbug\b",
        r"\bvulnerabil",
        r"\bprompt engineering\b",
    ],
    "requirements engineering": [
        r"\brequirements? engineering\b",
        r"\brequirements?\b",
        r"\bspecification\b",
        r"\balignment\b",
        r"\bfairness\b",
        r"\binterpretability\b",
    ],
    "dataset construction": [
        r"\bdatasets?\b",
        r"\bdata quality\b",
        r"\btraining data\b",
        r"\bdata curation\b",
        r"\bdata poisoning\b",
        r"\bcontamination\b",
        r"\bbenchmark contamination\b",
    ],
    "development and enhancement": [
        r"\bfine[- ]?tuning\b",
        r"\bpre[- ]?training\b",
        r"\bpeft\b",
        r"\blora\b",
        r"\brlhf\b",
        r"\bcontinual learning\b",
        r"\bcatastrophic forgetting\b",
        r"\bmodel editing\b",
    ],
    "model integration": [
        r"\brag\b",
        r"\bretrieval[- ]?augmented generation\b",
        r"\bagents?\b",
        r"\btools?\b",
        r"\btool[- ]?integrated\b",
        r"\bmulti[- ]?agent\b",
        r"\bmultimodal\b",
        r"\bmcp\b",
        r"\bmodel context protocol\b",
        r"\bprompt injection\b",
    ],
    "testing and evaluation": [
        r"\btesting\b",
        r"\bregression testing\b",
        r"\bevaluation\b",
        r"\bbenchmark",
        r"\bllm-as-a-judge\b",
        r"\bjudge\b",
        r"\bhallucination\b",
        r"\btest oracle\b",
        r"\bmetamorphic testing\b",
        r"\bsecurity\b",
        r"\bprivacy\b",
        r"\bbias\b",
        r"\btrust\b",
        r"\btrustworthy\b",
    ],
    "deployment and operations": [
        r"\bdeployment\b",
        r"\bllmops\b",
        r"\bmlops\b",
        r"\binference\b",
        r"\bserving\b",
        r"\bedge\b",
        r"\bcloud\b",
        r"\bscheduling\b",
        r"\borchestration\b",
        r"\befficien",
        r"\benergy\b",
        r"\bquantization\b",
    ],
    "maintenance and evolution": [
        r"\bmaintenance\b",
        r"\bevolution\b",
        r"\btechnical debt\b",
        r"\bdrift\b",
        r"\bmonitoring\b",
        r"\brollback\b",
        r"\bmodel update\b",
        r"\bforgetting\b",
    ],
}

NEGATIVE_PATTERNS = [
    r"\bmedical\b",
    r"\bmedicine\b",
    r"\bclinical\b",
    r"\bfinancial\b",
    r"\bfinance\b",
    r"\blegal\b",
    r"\beducation\b",
    r"\bchemistry\b",
    r"\bbiology\b",
    r"\bmaterials?\b",
    r"\brobot\b",
    r"\bhumanoid\b",
    r"\bvision foundation model\b",
    r"\bremote sensing\b",
    r"\bsatellite\b",
    r"\btranslation\b",
    r"\bspeech\b",
]

SECONDARY_STUDY_PATTERNS = [
    r"\bsurvey\b",
    r"\bsystematic literature review\b",
    r"\bliterature review\b",
    r"\breview\b",
    r"\boverview\b",
    r"\bcomprehensive\b",
]

EVIDENCE_PATTERNS = [
    r"\bempirical\b",
    r"\bbenchmark",
    r"\bdataset",
    r"\bcase stud",
    r"\bexperience report\b",
    r"\btechnical report\b",
]

SE_TASK_PATTERNS = [
    r"\bcode generation\b",
    r"\bcode completion\b",
    r"\bcode repair\b",
    r"\bprogram repair\b",
    r"\btest generation\b",
    r"\bbug detection\b",
    r"\bvulnerability detection\b",
    r"\bsoftware testing\b",
    r"\brequirements? engineering\b",
    r"\btechnical debt\b",
]

PREFERRED_ARXIV_CATEGORIES = {
    "cs.SE",
    "cs.AI",
    "cs.CL",
    "cs.LG",
    "cs.PL",
    "cs.CR",
    "cs.DC",
    "cs.HC",
    "cs.IR",
}


def cleanup(text: str) -> str:
    text = text or ""
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^]]*\])?\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    return re.sub(r"\s+", " ", text.replace("{", "").replace("}", "").replace("~", " ")).strip()


def norm_title(text: str) -> str:
    text = cleanup(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_doi(text: str | None) -> str:
    text = (text or "").strip().lower()
    return text.replace("https://doi.org/", "").replace("http://doi.org/", "")


def arxiv_ids(text: str) -> set[str]:
    found: set[str] = set()
    for pattern in [
        r"(?:arxiv[:./ ]+|arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)([0-9]{4}\.[0-9]{4,5})(?:v\d+)?",
        r"(?<![a-z0-9./])([0-9]{4}\.[0-9]{4,5})(?:v\d+)?(?![a-z0-9./])",
    ]:
        for match in re.finditer(pattern, text or "", re.I):
            found.add(match.group(1))
    return found


def any_match(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text, re.I) for pattern in patterns)


def matched_phases(text: str) -> set[str]:
    phases: set[str] = set()
    for phase, patterns in PHASE_PATTERNS.items():
        if any_match(patterns, text):
            phases.add(phase)
    return phases


def source_rows(path: Path, source_group: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if source_group == "arxiv":
                title = row.get("title", "")
                ids = arxiv_ids(" ".join([row.get("arxiv_id", ""), row.get("url", "")]))
                rows.append(
                    {
                        "source_group": "arxiv",
                        "sources": "arxiv",
                        "source_ids": ";".join(sorted(ids)),
                        "title": title,
                        "year": (row.get("published", "") or "")[:4],
                        "venue": "arXiv",
                        "doi": "",
                        "url": row.get("url", ""),
                        "citation_count": "",
                        "query_ids": row.get("query_ids", ""),
                        "phases": row.get("phases", ""),
                        "categories": row.get("categories", ""),
                    }
                )
            else:
                sources = set(filter(None, str(row.get("sources", "")).lower().split(";")))
                groups = set()
                if sources & {"openalex", "crossref", "dblp"}:
                    groups.add("bibliographic")
                if "arxiv" in sources:
                    groups.add("arxiv")
                if not groups:
                    groups.add(source_group)
                rows.append(
                    {
                        "source_group": ";".join(sorted(groups)),
                        "sources": row.get("sources", ""),
                        "source_ids": row.get("source_ids", ""),
                        "title": row.get("title", ""),
                        "year": row.get("year", ""),
                        "venue": row.get("venue", ""),
                        "doi": norm_doi(row.get("doi")),
                        "url": row.get("url", ""),
                        "citation_count": row.get("citation_count", ""),
                        "query_ids": row.get("query_ids", ""),
                        "phases": row.get("phases", ""),
                        "categories": row.get("categories", ""),
                    }
                )
    return rows


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_rows: list[dict[str, Any]] = []
    for row in rows:
        row = dict(row)
        ids = arxiv_ids(" ".join([row.get("source_ids", ""), row.get("url", ""), row.get("doi", "")]))
        row["arxiv_ids"] = ";".join(sorted(ids))
        title_key = norm_title(row.get("title", ""))
        doi = norm_doi(row.get("doi"))
        if not title_key and not doi and not ids:
            continue
        valid_rows.append(row)

    parent = list(range(len(valid_rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    seen: dict[str, int] = {}
    for index, row in enumerate(valid_rows):
        title_key = norm_title(row.get("title", ""))
        identifiers = [f"title:{title_key}"] if title_key else []
        doi = norm_doi(row.get("doi"))
        if doi:
            identifiers.append(f"doi:{doi}")
        identifiers.extend(f"arxiv:{item}" for item in filter(None, row.get("arxiv_ids", "").split(";")))
        for identifier in identifiers:
            if identifier in seen:
                union(index, seen[identifier])
            else:
                seen[identifier] = index

    components: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(valid_rows):
        components[find(index)].append(row)

    merged: list[dict[str, Any]] = []
    for component in components.values():
        current = dict(component[0])
        for row in component[1:]:
            for field in ("source_group", "sources", "source_ids", "query_ids", "phases", "categories", "arxiv_ids"):
                values = set(filter(None, (value.strip() for value in str(current.get(field, "")).split(";"))))
                values.update(filter(None, (value.strip() for value in str(row.get(field, "")).split(";"))))
                current[field] = ";".join(sorted(values))
            for field in ("title", "doi", "url", "venue", "year"):
                if not current.get(field) and row.get(field):
                    current[field] = row[field]
            if citation_count(row) > citation_count(current):
                current["citation_count"] = row.get("citation_count", "")
        merged.append(current)
    return merged


def score_record(row: dict[str, Any]) -> tuple[int, list[str], set[str]]:
    text = " ".join([row.get("title", ""), row.get("venue", ""), row.get("query_ids", ""), row.get("phases", "")]).lower()
    title_text = row.get("title", "").lower()
    categories = set(filter(None, re.split(r"[;\s]+", row.get("categories", ""))))
    phases = matched_phases(text)
    score = 0
    reasons: list[str] = []

    if any_match(LLM_PATTERNS, text):
        score += 3
        reasons.append("LLM signal")
    if phases:
        score += 2 + min(3, len(phases))
        reasons.append("lifecycle signal")
    if "whole lifecycle" in phases or re.search(r"\bsoftware engineering\b", text, re.I):
        score += 2
        reasons.append("SE signal")
    source_groups = set(filter(None, str(row.get("source_group", "")).split(";")))
    if "bibliographic" in source_groups:
        score += 2
        reasons.append("OpenAlex/Crossref/DBLP source")
    if any_match(SECONDARY_STUDY_PATTERNS, title_text):
        score += 2
        reasons.append("secondary-study signal")
    if any_match(EVIDENCE_PATTERNS, title_text):
        score += 1
        reasons.append("evidence signal")
    if any_match(SE_TASK_PATTERNS, title_text):
        score += 2
        reasons.append("SE task signal")
    if "arxiv" in source_groups and "cs.SE" in categories:
        score += 3
        reasons.append("cs.SE arXiv category")
    elif "arxiv" in source_groups and categories & PREFERRED_ARXIV_CATEGORIES:
        score += 1
        reasons.append("preferred arXiv category")
    source_values = list(filter(None, str(row.get("sources", "")).split(";")))
    if len(source_values) > 1:
        score += 1
        reasons.append("multiple sources")
    try:
        citations = int(float(row.get("citation_count") or 0))
    except ValueError:
        citations = 0
    if citations >= 100:
        score += 2
        reasons.append("high citation count")
    elif citations >= 20:
        score += 1
        reasons.append("citation count")
    if any_match(NEGATIVE_PATTERNS, title_text) and not re.search(r"\bsoftware engineering\b|\bcode\b|\bprogram\b|\btesting\b|\brequirement", title_text, re.I):
        score -= 3
        reasons.append("domain-specific negative signal")
    if "arxiv" in source_groups and categories and not (categories & PREFERRED_ARXIV_CATEGORIES):
        score -= 2
        reasons.append("non-preferred arXiv category")
    return score, reasons, phases


SE_PROTECTIVE_PATTERN = r"\bsoftware engineering\b|\bcode\b|\bprogram\b|\btesting\b|\brequirement"
SE_CENTRALITY_PATTERN = r"\bsoftware engineering\b|\bcode\b|\bprogram\b|\btesting\b|\brequirements?\b|\bbug\b|\bvulnerabil"


def source_values(row: dict[str, Any]) -> set[str]:
    return set(filter(None, str(row.get("sources", "")).lower().split(";")))


def arxiv_categories(row: dict[str, Any]) -> set[str]:
    return set(filter(None, re.split(r"[;\s]+", row.get("categories", ""))))


def domain_specific_without_se(title_text: str) -> bool:
    return any_match(NEGATIVE_PATTERNS, title_text) and not re.search(SE_PROTECTIVE_PATTERN, title_text, re.I)


def has_se_centrality(text: str, title_text: str, phases: set[str]) -> bool:
    return (
        "whole lifecycle" in phases
        or bool(re.search(SE_CENTRALITY_PATTERN, text, re.I))
        or any_match(SE_TASK_PATTERNS, title_text)
    )


def is_focused_screening_candidate(
    row: dict[str, Any], phases: set[str]
) -> tuple[bool, list[str], dict[str, bool], list[str]]:
    text = " ".join([row.get("title", ""), row.get("venue", ""), row.get("query_ids", ""), row.get("phases", "")]).lower()
    title_text = row.get("title", "").lower()
    categories = arxiv_categories(row)
    sources = source_values(row)
    source_groups = set(filter(None, str(row.get("source_group", "")).lower().split(";")))

    has_llm = any_match(LLM_PATTERNS, text)
    has_lifecycle = bool(phases)
    has_se_focus = has_se_centrality(text, title_text, phases)
    reliable_source = bool(sources & {"openalex", "crossref", "dblp"}) or "bibliographic" in source_groups or "cs.SE" in categories
    has_secondary_signal = any_match(SECONDARY_STUDY_PATTERNS, title_text)
    has_task_signal = any_match(SE_TASK_PATTERNS, title_text)
    has_supported_evidence_signal = any_match(EVIDENCE_PATTERNS, title_text) and len(sources) > 1
    has_evidence_route = has_secondary_signal or has_task_signal or has_supported_evidence_signal
    not_domain_specific = not domain_specific_without_se(title_text)

    reasons = []
    if has_llm:
        reasons.append("LLM signal")
    if has_lifecycle:
        reasons.append("lifecycle signal")
    if has_se_focus:
        reasons.append("SE centrality signal")
    if reliable_source:
        reasons.append("formal source or cs.SE arXiv category")
    if has_secondary_signal:
        reasons.append("secondary-study signal")
    if has_task_signal:
        reasons.append("SE task signal")
    if has_supported_evidence_signal:
        reasons.append("multi-source evidence signal")
    if not not_domain_specific:
        reasons.append("domain-specific without SE signal")

    keep = (
        has_llm
        and has_lifecycle
        and has_se_focus
        and reliable_source
        and has_evidence_route
        and not_domain_specific
    )
    checks = {
        "has_llm_signal": has_llm,
        "has_lifecycle_signal": has_lifecycle,
        "has_se_centrality": has_se_focus,
        "has_traceable_source": reliable_source,
        "has_secondary_study_signal": has_secondary_signal,
        "has_se_task_signal": has_task_signal,
        "has_multi_source_evidence_signal": has_supported_evidence_signal,
        "has_evidence_route": has_evidence_route,
        "not_domain_specific": not_domain_specific,
    }
    failed_gates = []
    if not has_llm:
        failed_gates.append("no LLM signal")
    if not has_lifecycle:
        failed_gates.append("no lifecycle signal")
    if not has_se_focus:
        failed_gates.append("no SE centrality signal")
    if not reliable_source:
        failed_gates.append("no traceable source")
    if not has_evidence_route:
        failed_gates.append("no supported evidence route")
    if not not_domain_specific:
        failed_gates.append("domain-specific without SE signal")

    return keep, reasons, checks, failed_gates


def citation_count(row: dict[str, Any]) -> int:
    try:
        return int(float(row.get("citation_count") or 0))
    except ValueError:
        return 0


def rank_key(row: dict[str, Any]) -> tuple[int, int, int, str, str]:
    source_bonus = 1 if "bibliographic" in set(filter(None, str(row.get("source_group", "")).split(";"))) else 0
    return (
        int(row.get("score") or 0),
        source_bonus,
        citation_count(row),
        str(row.get("year", "")),
        row.get("title", ""),
    )


def strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        out = ""
        escaped = False
        for char in line:
            if char == "%" and not escaped:
                break
            out += char
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
        lines.append(out)
    return "\n".join(lines)


def active_cited_keys(main_path: Path) -> list[str]:
    text = strip_comments(main_path.read_text(errors="replace"))
    keys: list[str] = []
    pattern = re.compile(
        r"\\(?:cite|citep|citet|citealp|citeauthor|citeyear|citeyearpar|citeA|citeN|shortcite|citeNP)\s*(?:\[[^]]*\]\s*){0,2}\{([^}]*)\}"
    )
    for match in pattern.finditer(text):
        for key in match.group(1).split(","):
            key = key.strip()
            if key and key not in keys:
                keys.append(key)
    return keys


def parse_bib(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(errors="replace")
    entries: dict[str, dict[str, str]] = {}
    pos = 0
    while True:
        start = text.find("@", pos)
        if start < 0:
            break
        match = re.match(r"@\s*([A-Za-z]+)\s*\{\s*([^,]+)\s*,", text[start:])
        if not match:
            pos = start + 1
            continue
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        body_start = start + match.end()
        depth = 1
        idx = body_start
        while idx < len(text) and depth > 0:
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
            idx += 1
        body = text[body_start : idx - 1]
        fields = {"key": key, "entrytype": entry_type, "body": body}
        offset = 0
        while offset < len(body):
            field_match = re.search(r"([A-Za-z][A-Za-z0-9_\-]*)\s*=\s*", body[offset:])
            if not field_match:
                break
            name = field_match.group(1).lower()
            value_start = offset + field_match.end()
            while value_start < len(body) and body[value_start].isspace():
                value_start += 1
            if value_start >= len(body):
                break
            if body[value_start] == "{":
                depth = 1
                end = value_start + 1
                while end < len(body) and depth > 0:
                    if body[end] == "{":
                        depth += 1
                    elif body[end] == "}":
                        depth -= 1
                    end += 1
                value = body[value_start + 1 : end - 1]
                offset = end
            elif body[value_start] == '"':
                end = value_start + 1
                escaped = False
                while end < len(body):
                    if body[end] == '"' and not escaped:
                        break
                    escaped = body[end] == "\\" and not escaped
                    if body[end] != "\\":
                        escaped = False
                    end += 1
                value = body[value_start + 1 : end]
                offset = end + 1
            else:
                end = value_start
                while end < len(body) and body[end] not in ",\n":
                    end += 1
                value = body[value_start:end].strip()
                offset = end
            fields[name] = cleanup(value)
        entries[key] = fields
        pos = idx
    return entries


def cited_records(main_path: Path, bib_path: Path) -> list[dict[str, Any]]:
    scholarly_types = {"article", "inproceedings", "conference", "proceedings", "book", "incollection", "inbook", "phdthesis", "mastersthesis", "techreport", "unpublished"}
    entries = parse_bib(bib_path)
    records: list[dict[str, Any]] = []
    for key in active_cited_keys(main_path):
        fields = entries.get(key)
        if not fields:
            continue
        blob = " ".join(fields.get(k, "") for k in ["journal", "booktitle", "url", "doi", "archiveprefix", "eprinttype", "publisher", "body"]).lower()
        if "github.com" in blob or "huggingface.co" in blob:
            continue
        if fields.get("entrytype") not in scholarly_types and not ("arxiv" in blob or fields.get("doi")):
            continue
        ids = arxiv_ids(blob)
        if fields.get("eprint") and fields.get("archiveprefix", "").lower() == "arxiv":
            ids.add(re.sub(r"v\d+$", "", fields["eprint"]))
        records.append(
            {
                "key": key,
                "title": cleanup(fields.get("title", "")),
                "norm_title": norm_title(fields.get("title", "")),
                "doi": norm_doi(fields.get("doi")),
                "arxiv_ids": ids,
            }
        )
    return records


def load_cited_snapshot(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            title = row.get("title", "")
            records.append(
                {
                    "key": row.get("key", ""),
                    "title": title,
                    "norm_title": norm_title(title),
                    "doi": norm_doi(row.get("doi")),
                    "arxiv_ids": set(filter(None, row.get("arxiv_ids", "").split(";"))),
                }
            )
    return records


def import_cited_coverage_snapshot(path: Path, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_title = {norm_title(row.get("title", "")): row for row in candidates}
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            candidate = by_title.get(norm_title(row.get("candidate_title", "")))
            title = row.get("bib_title", "")
            records.append(
                {
                    "key": row.get("bib_key", ""),
                    "title": title,
                    "norm_title": norm_title(title),
                    "doi": norm_doi(candidate.get("doi")) if candidate else "",
                    "arxiv_ids": set(filter(None, str(candidate.get("arxiv_ids", "")).split(";"))) if candidate else set(),
                }
            )
    return records


def write_cited_snapshot(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "title", "doi", "arxiv_ids"])
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "key": record["key"],
                    "title": record["title"],
                    "doi": record["doi"],
                    "arxiv_ids": ";".join(sorted(record["arxiv_ids"])),
                }
            )


def evaluate_coverage(shortlist: list[dict[str, Any]], cited: list[dict[str, Any]]) -> tuple[list[tuple[dict[str, Any], dict[str, Any], str]], list[dict[str, Any]]]:
    by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_doi: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arxiv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in shortlist:
        title = norm_title(row.get("title", ""))
        if title:
            by_title[title].append(row)
        doi = norm_doi(row.get("doi"))
        if doi:
            by_doi[doi].append(row)
        for aid in filter(None, str(row.get("arxiv_ids", "")).split(";")):
            by_arxiv[aid].append(row)

    matched = []
    unmatched = []
    for record in cited:
        row = None
        method = ""
        if record["doi"] and record["doi"] in by_doi:
            row = by_doi[record["doi"]][0]
            method = "doi"
        if row is None:
            for aid in record["arxiv_ids"]:
                if aid in by_arxiv:
                    row = by_arxiv[aid][0]
                    method = "arxiv_id"
                    break
        if row is None and record["norm_title"] in by_title:
            row = by_title[record["norm_title"]][0]
            method = "title_exact"
        if row:
            matched.append((record, row, method))
        else:
            unmatched.append(record)
    return matched, unmatched


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bibliographic", action="append", required=True, help="Bibliographic CSV; repeat to merge exports.")
    parser.add_argument("--arxiv", action="append", help="arXiv CSV; repeat to merge frozen and incremental exports.")
    parser.add_argument("--main", default="main.tex")
    parser.add_argument("--bib", default="acmart.bib")
    parser.add_argument("--out", default="comments/literature_search/filtered_candidates")
    parser.add_argument("--target-size", type=int, default=500)
    parser.add_argument("--min-score", type=int, default=5)
    parser.add_argument("--skip-coverage", action="store_true", help="Skip matching against a manuscript bibliography.")
    parser.add_argument("--cited-snapshot")
    parser.add_argument("--import-cited-coverage")
    parser.add_argument("--write-cited-snapshot")
    args = parser.parse_args()

    bibliographic_paths = args.bibliographic
    arxiv_paths = args.arxiv or []
    rows = []
    for path in bibliographic_paths:
        rows.extend(source_rows(Path(path), "bibliographic"))
    for path in arxiv_paths:
        rows.extend(source_rows(Path(path), "arxiv"))
    deduped = dedupe(rows)
    scored: list[dict[str, Any]] = []
    llm_lifecycle_records: list[dict[str, Any]] = []
    focused_candidates: list[dict[str, Any]] = []
    for row in deduped:
        score, reasons, phases = score_record(row)
        row["score"] = score
        row["filter_reasons"] = ";".join(reasons)
        row["matched_filter_phases"] = ";".join(sorted(phases))
        text = " ".join([row.get("title", ""), row.get("venue", ""), row.get("query_ids", ""), row.get("phases", "")]).lower()
        if any_match(LLM_PATTERNS, text) and phases:
            llm_lifecycle_records.append(row)
        focused, focused_reasons, focused_checks, failed_gates = is_focused_screening_candidate(row, phases)
        row["focused_screening_reasons"] = ";".join(focused_reasons)
        for name, value in focused_checks.items():
            row[name] = int(value)
        row["focused_keep"] = int(focused)
        row["focused_decision"] = "keep" if focused else "exclude"
        row["focused_exclusion_reasons"] = ";".join(failed_gates)
        if focused:
            focused_candidates.append(row)
        if score >= args.min_score:
            scored.append(row)
    scored.sort(key=rank_key, reverse=True)
    focused_candidates.sort(key=rank_key, reverse=True)
    ranked_shortlist = scored[: args.target_size]
    focused_shortlist = focused_candidates[: args.target_size]

    if args.skip_coverage:
        cited = []
    elif args.import_cited_coverage:
        cited = import_cited_coverage_snapshot(Path(args.import_cited_coverage), deduped)
    elif args.cited_snapshot:
        cited = load_cited_snapshot(Path(args.cited_snapshot))
    else:
        cited = cited_records(Path(args.main), Path(args.bib))
    if args.write_cited_snapshot:
        write_cited_snapshot(Path(args.write_cited_snapshot), cited)

    ranked_matched, ranked_unmatched = evaluate_coverage(ranked_shortlist, cited)
    focused_matched, focused_unmatched = evaluate_coverage(focused_shortlist, cited)
    all_candidate_matches, _ = evaluate_coverage(deduped, cited)

    qgs_rows: dict[str, dict[str, Any]] = {}
    for _, row, _ in all_candidate_matches:
        doi = norm_doi(row.get("doi"))
        ids = list(filter(None, str(row.get("arxiv_ids", "")).split(";")))
        title_key = norm_title(row.get("title", ""))
        key = f"doi:{doi}" if doi else f"arxiv:{ids[0]}" if ids else f"title:{title_key}"
        qgs_rows[key] = row
    for row in scored:
        if len(qgs_rows) >= args.target_size:
            break
        doi = norm_doi(row.get("doi"))
        ids = list(filter(None, str(row.get("arxiv_ids", "")).split(";")))
        title_key = norm_title(row.get("title", ""))
        key = f"doi:{doi}" if doi else f"arxiv:{ids[0]}" if ids else f"title:{title_key}"
        qgs_rows.setdefault(key, row)
    qgs_shortlist = sorted(qgs_rows.values(), key=rank_key, reverse=True)[: args.target_size]
    qgs_matched, qgs_unmatched = evaluate_coverage(qgs_shortlist, cited)
    coverage_denominator = len(cited) or 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    deduped_fields = [
        "source_group",
        "sources",
        "source_ids",
        "title",
        "year",
        "venue",
        "doi",
        "arxiv_ids",
        "url",
        "citation_count",
        "query_ids",
        "phases",
        "categories",
    ]
    with (out_dir / "deduplicated_records.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=deduped_fields)
        writer.writeheader()
        for row in sorted(deduped, key=rank_key, reverse=True):
            writer.writerow({field: row.get(field, "") for field in deduped_fields})

    scope_fields = [
        "title",
        "year",
        "venue",
        "doi",
        "arxiv_ids",
        "url",
        "source_group",
        "sources",
        "query_ids",
        "phases",
        "matched_filter_phases",
        "has_llm_signal",
        "has_lifecycle_signal",
        "has_se_centrality",
        "has_traceable_source",
        "has_secondary_study_signal",
        "has_se_task_signal",
        "has_multi_source_evidence_signal",
        "has_evidence_route",
        "not_domain_specific",
        "focused_keep",
        "focused_decision",
        "focused_exclusion_reasons",
        "focused_screening_reasons",
    ]
    with (out_dir / "scope_screening_decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=scope_fields)
        writer.writeheader()
        for row in sorted(llm_lifecycle_records, key=rank_key, reverse=True):
            writer.writerow({field: row.get(field, "") for field in scope_fields})

    fields = [
        "score",
        "filter_reasons",
        "focused_screening_reasons",
        "matched_filter_phases",
        "query_ids",
        "phases",
        "source_group",
        "sources",
        "title",
        "year",
        "venue",
        "doi",
        "arxiv_ids",
        "url",
        "citation_count",
        "categories",
    ]
    candidate_outputs = [("filtered_candidates.csv", focused_shortlist)]
    if not args.skip_coverage:
        candidate_outputs.extend(
            [
                ("filtered_candidates_ranked_top500.csv", ranked_shortlist),
                ("filtered_candidates_qgs_calibrated.csv", qgs_shortlist),
            ]
        )
    for filename, records in candidate_outputs:
        with (out_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in records:
                writer.writerow({field: row.get(field, "") for field in fields})

    coverage_outputs = []
    if not args.skip_coverage:
        coverage_outputs = [
            ("coverage_against_cited_refs_ranked_top500.csv", ranked_matched, ranked_unmatched),
            ("coverage_against_cited_refs.csv", focused_matched, focused_unmatched),
            ("coverage_against_cited_refs_qgs_calibrated.csv", qgs_matched, qgs_unmatched),
        ]
    for filename, matches, misses in coverage_outputs:
        with (out_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            fields2 = ["status", "match_method", "bib_key", "bib_title", "candidate_title", "candidate_score", "candidate_sources", "candidate_query_ids"]
            writer = csv.DictWriter(handle, fieldnames=fields2)
            writer.writeheader()
            for record, row, method in matches:
                writer.writerow(
                    {
                        "status": "matched",
                        "match_method": method,
                        "bib_key": record["key"],
                        "bib_title": record["title"],
                        "candidate_title": row.get("title", ""),
                        "candidate_score": row.get("score", ""),
                        "candidate_sources": row.get("sources", ""),
                        "candidate_query_ids": row.get("query_ids", ""),
                    }
                )
            for record in misses:
                writer.writerow({"status": "unmatched", "bib_key": record["key"], "bib_title": record["title"]})

    source_counter = Counter(row.get("source_group", "") for row in focused_shortlist)
    phase_counter = Counter()
    for row in focused_shortlist:
        for phase in filter(None, str(row.get("matched_filter_phases", "")).split(";")):
            phase_counter[phase] += 1
    method_counter = Counter(method for _, _, method in focused_matched)

    lines = [
        "# Reproducible Candidate Filtering Summary",
        "",
        "## Pipeline",
        "",
        "1. Merge OpenAlex, Crossref, DBLP, and arXiv records exported in previous retrieval runs.",
        "2. Deduplicate records by DOI, arXiv ID, and normalized title.",
        "3. Retain records that contain both explicit LLM signals and SE lifecycle signals.",
        "4. Build the focused screening set by requiring SE centrality, a formal bibliographic source or arXiv cs.SE category, and either a secondary-study signal, an SE task signal, or a multi-source evidence signal.",
        "5. Exclude domain-specific records that do not contain explicit SE terms, then sort the focused screening set for inspection.",
        "",
        "## Counts",
        "",
        f"- Raw input records: {len(rows)}",
        f"- Deduplicated records: {len(deduped)}",
        f"- Records with both LLM and SE lifecycle signals: {len(llm_lifecycle_records)}",
        f"- Focused screening candidates: {len(focused_candidates)}",
        f"- Focused screening shortlist: {len(focused_shortlist)}",
        "",
        "## Shortlist by Source Group",
    ]
    for source, count in source_counter.most_common():
        lines.append(f"- {source}: {count}")
    lines.extend(["", "## Shortlist by Matched Lifecycle Signal"])
    for phase, count in phase_counter.most_common():
        lines.append(f"- {phase}: {count}")
    if not args.skip_coverage:
        lines.extend(
            [
                "",
                f"## Cited-Reference Coverage",
                "",
                f"- Active cited scholarly references: {len(cited)}",
                f"- Retained in focused screening shortlist: {len(focused_matched)}",
                f"- Focused coverage: {len(focused_matched) / coverage_denominator * 100:.2f}%",
                "",
                "## Cited-Reference Matching Method",
            ]
        )
        for method, count in method_counter.most_common():
            lines.append(f"- {method}: {count}")
    lines.extend([
        "",
        "## Outputs",
        "",
        "- `deduplicated_records.csv`",
        "- `scope_screening_decisions.csv`",
        "- `filtered_candidates.csv`",
        "",
        "## Interpretation",
        "",
        "- The focused screening shortlist is the stricter rule-based set reported in the manuscript workflow.",
        "- The final literature set is formed through author discussion, full-text screening, targeted supplementary search, and backward/forward citation checking.",
    ])
    (out_dir / "filtering_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"raw input records: {len(rows)}")
    print(f"deduped records: {len(deduped)}")
    print(f"LLM+lifecycle records: {len(llm_lifecycle_records)}")
    print(f"focused screening candidates: {len(focused_candidates)}")
    print(f"focused shortlist: {len(focused_shortlist)}")
    if not args.skip_coverage:
        print(f"focused matched cited refs: {len(focused_matched)}/{len(cited)}")
    print(f"wrote {out_dir / 'filtering_summary.md'}")
    print(f"wrote {out_dir / 'deduplicated_records.csv'}")
    print(f"wrote {out_dir / 'scope_screening_decisions.csv'}")
    print(f"wrote {out_dir / 'filtered_candidates.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
