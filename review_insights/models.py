"""Core data types shared across the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

# Categories built from reading 740 real Critical Strike reviews (Oct-Dec 2026).
# Each maps to the team that would act on it.
CATEGORIES = {
    "pay_to_win": "Paying players get unfair power; can't compete or progress without paying (design/monetization)",
    "ads": "Too many or intrusive ads, ads that break the game, forced ad-watching for rewards (monetization)",
    "pricing_payments": "Prices too high, purchase not received, refunds, battle pass/subscription value (monetization/support)",
    "matchmaking": "Matched against much higher levels or gear, bots instead of players, teammates (design/backend)",
    "balance_nerfs": "Weapon/character balance, overpowered items, nerfs to items players paid for (design)",
    "performance_stability": "Crashes, freezes, stuck loading, lag, download size, optimization (dev)",
    "account_login": "Login options, account linking, lost accounts or progress (dev/support)",
    "controls_features": "Control requests (gyro, sprint, controller) and feature requests (friends, voice chat, modes) (design)",
    "bug": "Gameplay or UI glitches, e.g. shooting through walls (dev)",
    "misleading_marketing": "Store or social ads show a different game than the real one (marketing/UA)",
    "content_sensitivity": "Content players find offensive: political, religious, representation (community/legal)",
    "praise": "Positive feedback with no specific complaint",
    "other": "Too vague to act on, nonsense, or doesn't fit the above",
}
SENTIMENTS = ("negative", "neutral", "positive")
SEVERITIES = ("low", "medium", "high")


@dataclass
class Review:
    id: str
    text: str
    rating: int          # 1-5 stars
    date: str            # ISO date, YYYY-MM-DD
    app_version: str = ""
    language: str = ""
    helpful: int = 0     # "people found this helpful" votes on Google Play


@dataclass
class Classification:
    review_id: str
    category: str
    sentiment: str
    severity: str
    summary: str
    evidence: str                       # exact quote from the review that supports the label
    also: list[str] = field(default_factory=list)    # other issues the review mentions (max 2)
    labeled_by: str = "llm"             # "llm" or "rule"
    flags: list[str] = field(default_factory=list)   # filled in by verify.py

    def to_dict(self) -> dict:
        return asdict(self)
