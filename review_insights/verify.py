"""Checks that catch bad labels before they reach the report ("fast, but verified").

1. Evidence check (code, free): the quoted evidence must really appear in the review.
2. Consistency check (code, free): sentiment must not contradict the star rating.
3. Audit (LLM, sampled): a stronger model re-labels a random sample; we measure agreement.
"""
from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass, field

from .classify import classify_reviews
from .llm import LLMResult
from .models import Classification, Review


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^\w]+", " ", s).strip()


def check_evidence(c: Classification, review: Review) -> bool:
    """True if the evidence quote is found in the review (ignoring case and punctuation)."""
    ev = _norm(c.evidence)
    return bool(ev) and ev in _norm(review.text)


def check_consistency(c: Classification, review: Review) -> bool:
    if review.rating >= 4 and c.sentiment == "negative" and c.severity == "high":
        return False
    if review.rating <= 2 and c.sentiment == "positive":
        return False
    if c.category == "praise" and review.rating <= 2:
        return False
    return True


@dataclass
class VerifyReport:
    n: int
    evidence_failed: int = 0
    inconsistent: int = 0
    audit_sample: int = 0
    audit_agreement: float | None = None
    audit_disagreements: list[dict] = field(default_factory=list)

    @property
    def flag_rate(self) -> float:
        return round((self.evidence_failed + self.inconsistent) / self.n, 3) if self.n else 0.0


def run_checks(labels: list[Classification], reviews: list[Review]) -> VerifyReport:
    by_id = {r.id: r for r in reviews}
    rep = VerifyReport(n=len(labels))
    for c in labels:
        r = by_id[c.review_id]
        if "unclassified" in c.flags:
            continue
        # Rule labels quote the whole review, so the evidence check adds nothing (and emoji-only reviews would fail it).
        if c.labeled_by == "llm" and not check_evidence(c, r):
            c.flags.append("evidence_not_found")
            rep.evidence_failed += 1
        if not check_consistency(c, r):
            c.flags.append("rating_mismatch")
            rep.inconsistent += 1
    return rep


def audit(labels: list[Classification], reviews: list[Review], llm, audit_model: str,
          sample_size: int = 20, seed: int = 7) -> tuple[float | None, list[dict], list[LLMResult]]:
    """Re-label a random sample with a second model and report the category agreement rate."""
    if not reviews:
        return None, [], []
    sample = random.Random(seed).sample(reviews, min(sample_size, len(reviews)))
    second, calls = classify_reviews(sample, llm, audit_model)
    first = {c.review_id: c for c in labels}
    disagreements = [
        {"review_id": s.review_id, "first": first[s.review_id].category, "audit": s.category}
        for s in second if first[s.review_id].category != s.category
    ]
    agreement = round(1 - len(disagreements) / len(sample), 3)
    for d in disagreements:
        first[d["review_id"]].flags.append("audit_disagrees")
    return agreement, disagreements, calls
