"""Reading customer ticket files and mapping their columns onto the ticket fields.

Files are read as text only (no formulas, macros or type guessing). The mapping is suggested from
column names and must be confirmed by a person before the file is used.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

SUFFIXES = {".csv", ".xlsx"}
MAX_ROWS = 100_000
FIELDS = ("external_id", "subject", "body", "queue", "priority")
REQUIRED = {"labelled": ("body", "queue", "priority"), "batch": ("body",)}
SYNONYMS = {
    "external_id": ["ticket_id", "ticket id", "ticket_number", "ticket number", "id", "number", "key", "reference"],
    "subject": ["subject", "title", "summary", "short_description", "short description"],
    "body": ["body", "description", "text", "details", "message", "content"],
    "queue": ["queue", "category", "team", "assignment_group", "assignment group", "department", "group"],
    "priority": ["priority", "urgency", "severity"],
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, dtype=str, keep_default_na=False, engine="openpyxl")
    else:
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", sep=None, engine="python")
        except UnicodeDecodeError:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="latin-1", sep=None, engine="python")
    if len(df) > MAX_ROWS:
        raise ValueError(f"at most {MAX_ROWS:,} rows per file")
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("column names must be unique")
    return df


def suggest_mapping(columns: list[str]) -> dict[str, str]:
    """Suggest a column per field: exact synonym matches first, then a column whose name contains a synonym as
    a whole word (e.g. "Assigned Team" for queue). Only a suggestion: a person confirms the mapping."""
    by_norm = {_norm(c): c for c in columns}
    out: dict[str, str] = {}
    used: set[str] = set()
    for field in FIELDS:
        for syn in SYNONYMS[field]:
            col = by_norm.get(_norm(syn))
            if col and col not in used:
                out[field] = col
                used.add(col)
                break
    for field in FIELDS:
        if field in out:
            continue
        for syn in SYNONYMS[field]:
            if syn in _TOO_GENERIC:
                continue
            hits = [c for n, c in by_norm.items() if c not in used and f" {_norm(syn)} " in f" {n} "]
            if len(hits) == 1:
                out[field] = hits[0]
                used.add(hits[0])
                break
    return out


_TOO_GENERIC = {"id", "number", "key", "text", "group", "content", "message"}


def validate_mapping(mapping: dict[str, str], columns: list[str], kind: str) -> None:
    unknown = set(mapping) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s): {', '.join(sorted(unknown))}")
    missing = [f for f in REQUIRED[kind] if not mapping.get(f)]
    if missing:
        raise ValueError(f"map a column to: {', '.join(missing)}")
    for field, col in mapping.items():
        if col and col not in columns:
            raise ValueError(f"column '{col}' (for {field}) is not in the file")
    chosen = [c for c in mapping.values() if c]
    if len(set(chosen)) != len(chosen):
        raise ValueError("each column can be mapped to one field only")


def mapped_frame(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for field in FIELDS:
        col = mapping.get(field)
        out[field] = df[col].astype(str).str.strip() if col else ""
    out["source_row"] = df.index + 2  # spreadsheet row number (header is row 1)
    return out
