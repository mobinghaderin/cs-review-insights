"""Measure label accuracy against reviews a human has labelled ("gold" labels).

Workflow:
  1. `label-sheet` picks a sample of real reviews into a CSV with an empty gold_category column.
  2. A person fills in gold_category (spreadsheet), using the definitions in models.CATEGORIES.
  3. `eval` compares the pipeline's labels with the human ones.
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from .classify import classify_reviews, rule_label
from .models import CATEGORIES, Review


def write_label_sheet(reviews: list[Review], path: str | Path, n: int = 100, seed: int = 13) -> int:
    """Sample reviews for hand-labelling. Most come from reviews the LLM would see (the hard part);
    a few rule-labelled ones are included to check the free rule too."""
    rng = random.Random(seed)
    llm_pool = [r for r in reviews if rule_label(r) is None]
    rule_pool = [r for r in reviews if rule_label(r) is not None]
    k_rule = min(len(rule_pool), max(1, n // 10))
    sample = rng.sample(llm_pool, min(len(llm_pool), n - k_rule)) + rng.sample(rule_pool, k_rule)
    rng.shuffle(sample)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "date", "rating", "text", "gold_category", "label_source", "notes"])
        for r in sample:
            w.writerow([r.id, r.date, r.rating, r.text, "", "human", ""])
    return len(sample)


def load_labeled(path: str | Path) -> tuple[list[Review], dict[str, str], int]:
    """Read a filled-in CSV (or JSON). Rows without a gold label are skipped and counted."""
    path = Path(path)
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    labeled = [r for r in rows if str(r.get("gold_category", "")).strip()]
    bad = [r["gold_category"] for r in labeled if r["gold_category"].strip().lower() not in CATEGORIES]
    if bad:
        raise SystemExit(f"Unknown categories in the sheet: {sorted(set(bad))}. Allowed: {list(CATEGORIES)}")
    reviews = [Review(id=r["id"], text=r["text"], rating=int(r["rating"]), date=r["date"]) for r in labeled]
    gold = {r["id"]: r["gold_category"].strip().lower() for r in labeled}
    sources = {r["id"]: (r.get("label_source") or "human").strip().lower() for r in labeled}
    return reviews, gold, len(rows) - len(labeled), sources


def evaluate(reviews: list[Review], gold: dict[str, str], llm, model: str, sources: dict[str, str] | None = None) -> dict:
    """Strict accuracy: the main label matches the human label.
    Lenient accuracy: the human label is the main label OR one of the 'also mentioned' labels.
    Many real reviews name two issues, and two careful humans can disagree on which one is "main"."""
    labels, calls = classify_reviews(reviews, llm, model)
    pairs = [(gold[c.review_id], c.category) for c in labels]
    correct = sum(g == p for g, p in pairs)
    lenient = sum(gold[c.review_id] in [c.category, *c.also] for c in labels)
    sources = sources or {}
    by_label_source = {}
    for src in sorted(set(sources.values())):
        sub = [c for c in labels if sources.get(c.review_id) == src]
        by_label_source[src] = {"n": len(sub), "accuracy": round(sum(gold[c.review_id] == c.category for c in sub) / len(sub), 3)}
    per_cat = {}
    for cat in sorted(set(gold.values()) | {p for _, p in pairs}):
        tp = sum(g == cat and p == cat for g, p in pairs)
        predicted = sum(p == cat for _, p in pairs)
        actual = sum(g == cat for g, _ in pairs)
        per_cat[cat] = {
            "precision": round(tp / predicted, 2) if predicted else None,   # when we say X, how often is it X?
            "recall": round(tp / actual, 2) if actual else None,            # of all real X, how many did we find?
            "support": actual,
        }
    by_source = Counter((c.labeled_by, gold[c.review_id] == c.category) for c in labels)
    confusions = Counter((g, p) for g, p in pairs if g != p).most_common(6)
    return {
        "model": model, "n": len(pairs), "accuracy": round(correct / len(pairs), 3) if pairs else 0.0,
        "lenient_accuracy": round(lenient / len(pairs), 3) if pairs else 0.0,
        "by_who_labelled_gold": by_label_source,
        "rule_accuracy": _acc(by_source, "rule"), "llm_accuracy": _acc(by_source, "llm"),
        "unclassified": sum("unclassified" in c.flags for c in labels),     # model answer unreadable: a pipeline problem
        "stop_reasons": dict(Counter(c.stop_reason for c in calls)),
        "per_category": per_cat,
        "top_confusions": [{"gold": g, "predicted": p, "count": n} for (g, p), n in confusions],
        "calls": calls,
    }


def _acc(c: Counter, source: str) -> dict:
    ok, bad = c.get((source, True), 0), c.get((source, False), 0)
    return {"n": ok + bad, "accuracy": round(ok / (ok + bad), 3) if ok + bad else None}
