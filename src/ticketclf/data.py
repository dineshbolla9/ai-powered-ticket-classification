"""Download, clean and split the ticket dataset without train/test leakage.

Steps
1. keep English tickets; build the model text from subject + body; scrub personal data
2. drop empty texts and exact duplicates (all copies if the duplicates disagree on a label)
3. group near-duplicates (TF-IDF cosine similarity >= 0.6) so that a ticket and its
   paraphrase can never sit on both sides of a split
4. stratified group split into train / validation / test (about 71 / 14 / 14 %)
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from ticketclf.config import DATASET_SHA256, DATASET_URL, SEED, TARGETS
from ticketclf.text import dedupe_key, ticket_text

log = logging.getLogger(__name__)

NEAR_DUPLICATE_THRESHOLD = 0.6  # the source contains paraphrase families; see docs/data.md


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(target: Path) -> Path:
    """Download the dataset once and verify its checksum."""
    if target.exists() and sha256(target) == DATASET_SHA256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(DATASET_URL, timeout=300) as r, tmp.open("wb") as out:  # noqa: S310 - fixed https URL
        shutil.copyfileobj(r, out)
    digest = sha256(tmp)
    if digest != DATASET_SHA256:
        tmp.unlink()
        raise ValueError(f"checksum mismatch: expected {DATASET_SHA256}, got {digest}")
    tmp.replace(target)
    log.info("dataset downloaded", extra={"path": str(target)})
    return target


@dataclass
class PreparedData:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    report: dict


def load_english(raw_csv: Path) -> pd.DataFrame:
    raw = pd.read_csv(raw_csv)
    df = raw[raw["language"] == "en"].copy()
    df["ticket_id"] = df.index.astype(int)  # row position in the raw file, for traceability
    df["text"] = [ticket_text(s, b) for s, b in zip(df["subject"], df["body"], strict=True)]
    return df[["ticket_id", "text", *TARGETS, "type"]].reset_index(drop=True)


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df[df["text"].str.len() >= 10].copy()
    empty = len(df)
    df["_key"] = df["text"].map(dedupe_key)
    n_labels = df.groupby("_key")[list(TARGETS)].transform("nunique").max(axis=1)
    conflicting = df[n_labels > 1]
    df = df[n_labels <= 1]
    dup = df["_key"].duplicated()
    stats = {
        "dropped_conflicting_duplicates": len(conflicting),
        "dropped_exact_duplicates": int(dup.sum()),
        "after_length_filter": empty,
    }
    return df[~dup].drop(columns="_key").reset_index(drop=True), stats


def near_duplicate_groups(texts: pd.Series, threshold: float = NEAR_DUPLICATE_THRESHOLD) -> np.ndarray:
    """Connected components of the graph 'cosine(tfidf_i, tfidf_j) >= threshold'."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    x = vec.fit_transform(texts)
    n = x.shape[0]
    rows, cols = [], []
    for start in range(0, n, 2000):
        sim = (x[start : start + 2000] @ x.T).tocoo()
        keep = (sim.data >= threshold) & (sim.row + start != sim.col)
        rows.append(sim.row[keep] + start)
        cols.append(sim.col[keep])
    from scipy.sparse import coo_matrix

    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels


def leakage_audit(train_texts: pd.Series, test_texts: pd.Series) -> dict:
    """Similarity of each test ticket to its nearest training ticket (TF-IDF fitted on train)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(train_texts)
    a, b = vec.transform(train_texts), vec.transform(test_texts)
    nearest = np.concatenate([np.asarray((b[i : i + 1000] @ a.T).max(axis=1).todense()).ravel() for i in range(0, b.shape[0], 1000)])
    return {
        "nearest_train_cosine_median": round(float(np.median(nearest)), 3),
        "nearest_train_cosine_p99": round(float(np.percentile(nearest, 99)), 3),
        "nearest_train_cosine_max": round(float(nearest.max()), 3),
        "share_test_with_train_neighbour_ge_0_7": round(float((nearest >= 0.7).mean()), 4),
    }


def split(df: pd.DataFrame, groups: np.ndarray, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = df["queue"].to_numpy()
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, y, groups))
    rest = df.iloc[rest_idx]
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, y[rest_idx], groups[rest_idx]))
    return rest.iloc[tr].copy(), rest.iloc[va].copy(), df.iloc[test_idx].copy()


def _distribution(df: pd.DataFrame) -> dict:
    return {t: df[t].value_counts().sort_index().to_dict() for t in TARGETS}


def prepare(raw_csv: Path, out_dir: Path | None = None, sample: int | None = None) -> PreparedData:
    df = load_english(raw_csv)
    n_english = len(df)
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=SEED).reset_index(drop=True)
    df, dup_stats = drop_duplicates(df)
    groups = near_duplicate_groups(df["text"])
    df["group_id"] = groups
    train, val, test = split(df, groups)
    assert not set(train.group_id) & set(test.group_id), "group leakage train/test"
    assert not set(val.group_id) & set(test.group_id), "group leakage val/test"
    assert not set(train.group_id) & set(val.group_id), "group leakage train/val"
    sizes = pd.Series(groups).value_counts()
    audit = leakage_audit(train["text"], test["text"])
    report = {
        "source_file_sha256": sha256(raw_csv),
        "english_tickets": n_english,
        "sampled": sample,
        **dup_stats,
        "tickets_after_cleaning": len(df),
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "near_duplicate_groups_with_more_than_one_ticket": int((sizes > 1).sum()),
        "tickets_in_such_groups": int(sizes[sizes > 1].sum()),
        "largest_near_duplicate_group": int(sizes.iloc[0]),
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "leakage_audit_test_vs_train": audit,
        "distribution": {"train": _distribution(train), "val": _distribution(val), "test": _distribution(test)},
    }
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, part in (("train", train), ("val", val), ("test", test)):
            part.to_parquet(out_dir / f"{name}.parquet", index=False)
        (out_dir / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("data prepared", extra={"splits": report["split_sizes"]})
    return PreparedData(train, val, test, report)


def load_splits(processed_dir: Path) -> PreparedData:
    parts = {n: pd.read_parquet(processed_dir / f"{n}.parquet") for n in ("train", "val", "test")}
    report = json.loads((processed_dir / "data_report.json").read_text(encoding="utf-8"))
    return PreparedData(parts["train"], parts["val"], parts["test"], report)
