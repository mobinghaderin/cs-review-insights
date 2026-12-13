"""Where reviews come from: a local JSON file, or Google Play (optional dependency)."""
from __future__ import annotations

import json
from pathlib import Path

from .models import Review


def load_json(path: str | Path) -> list[Review]:
    """Load reviews saved earlier (or the bundled sample file)."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(rows, dict):          # files saved with metadata: {"meta": {...}, "reviews": [...]}
        rows = rows["reviews"]
    return [Review(**{k: r[k] for k in Review.__dataclass_fields__ if k in r}) for r in rows]


def save_json(reviews: list[Review], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps([r.__dict__ for r in reviews], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def fetch_google_play(app_id: str, count: int = 200, lang: str = "en", country: str = "us") -> list[Review]:
    """Fetch the newest public reviews from Google Play.

    Needs `pip install google-play-scraper`. Imported here, not at the top,
    so the rest of the project works without it.
    """
    try:
        from google_play_scraper import Sort, reviews as gp_reviews
    except ImportError as e:
        raise SystemExit("Install the optional dependency first: pip install google-play-scraper") from e

    result, _ = gp_reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST, count=count)
    return [
        Review(
            id=str(r["reviewId"]),
            text=r.get("content") or "",
            rating=int(r.get("score") or 0),
            date=r["at"].date().isoformat(),
            app_version=r.get("reviewCreatedVersion") or "",
            language=lang,
        )
        for r in result
        if (r.get("content") or "").strip()
    ]
