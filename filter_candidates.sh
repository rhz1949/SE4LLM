#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <deduped-bibliographic.csv> <output-dir> [arxiv.csv]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BIBLIOGRAPHIC_CSV="$1"
OUT_DIR="$2"
ARXIV_CSV="${3:-}"

if [[ ! -r "$BIBLIOGRAPHIC_CSV" ]]; then
  echo "Input is missing or unreadable: $BIBLIOGRAPHIC_CSV" >&2
  exit 1
fi

args=(
  --bibliographic "$BIBLIOGRAPHIC_CSV"
  --out "$OUT_DIR"
  --skip-coverage
)
if [[ -n "$ARXIV_CSV" ]]; then
  if [[ ! -r "$ARXIV_CSV" ]]; then
    echo "Input is missing or unreadable: $ARXIV_CSV" >&2
    exit 1
  fi
  args+=(--arxiv "$ARXIV_CSV")
fi

"$PYTHON_BIN" "$SCRIPT_DIR/scripts/filter_candidate_literature.py" "${args[@]}"
