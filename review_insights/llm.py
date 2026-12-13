"""A minimal Claude client using only the standard library, plus an offline fake.

Why no SDK? The project then has zero required dependencies, and every request
and retry is visible in about 60 lines.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

API_URL = "https://api.anthropic.com/v1/messages"


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str = ""        # "end_turn" is normal; "max_tokens" means the answer was cut off


class AnthropicClient:
    def __init__(self, api_key: str | None = None, max_retries: int = 3, timeout: int = 120):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise SystemExit("Set ANTHROPIC_API_KEY, or run with --offline to use the fake model.")
        self.max_retries = max_retries
        self.timeout = timeout

    def complete(self, model: str, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        # Note: no `temperature`. Newer Claude models reject it ("temperature is deprecated for this model").
        body = json.dumps({
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }).encode()
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        start = time.monotonic()
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as e:
                # 429 = rate limited, 5xx / 529 = overloaded: worth retrying. Anything else is our bug.
                if e.code in (429, 500, 502, 503, 529) and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Claude API error {e.code}: {e.read()[:300]!r}") from e
            except urllib.error.URLError:
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage", {})
        return LLMResult(text, model, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                         round(time.monotonic() - start, 2), data.get("stop_reason", ""))


# Keyword baseline. Two uses: run the pipeline without an API key, and give Claude a number to beat in `eval`.
# Order matters: the first matching rule wins.
_FAKE_RULES = [
    ("misleading_marketing", r"false advert|fake ads|not what the ads|different (game )?than shown|ads? (clearly )?showed"),
    ("pay_to_win", r"pay.?(to|2|for).?win|p2w|money (user|player)|spend(ing)? money|if you (don'?t )?pay|paid players"),
    ("ads", r"\bad+s?\b|advert|pop ?ups?"),
    ("pricing_payments", r"expensive|price|refund|purchase|battle ?pass|subscription|never received"),
    ("matchmaking", r"match.?mak|higher level|level \d+.*level \d+|lvl|\bbots?\b|teammates?"),
    ("balance_nerfs", r"nerf|overpowered|\bop\b weapon|balance"),
    ("performance_stability", r"crash|freez|stuck|loading|\blag|optimi|slow download|hang|won'?t (load|open)"),
    ("account_login", r"login|log in|sign.?in|account|linking"),
    ("controls_features", r"gyro|controller|sprint|slide|keyboard|voice chat|friends?|mode|offline"),
    ("bug", r"\bbug|glitch|through (the )?wall"),
    ("praise", r"good|nice|best|great|love|awesome|amazing|super|cool|fun|excellent"),
]


class FakeLLM:
    """Pretends to be Claude: classifies by keywords (a baseline) and writes a template summary."""

    def complete(self, model: str, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        block = re.search(r"<reviews>\s*(.*?)\s*</reviews>", user, re.S)
        if not block:   # summary request
            return LLMResult("Offline mode: the executive summary is written by Claude when an API key is set.", "fake")
        out = []
        for r in json.loads(block.group(1)):
            text = r["text"].lower()
            cat = next((c for c, pat in _FAKE_RULES if re.search(pat, text)), "other")
            sentiment = "positive" if r["rating"] >= 4 else "negative" if r["rating"] <= 2 else "neutral"
            severity = "high" if r["rating"] == 1 and cat != "praise" else "medium" if r["rating"] <= 3 else "low"
            first = re.split(r"(?<=[.!?])\s", r["text"].strip())[0][:200]
            out.append({"review_id": r["id"], "category": cat, "also": [], "sentiment": sentiment,
                        "severity": severity, "summary": first[:80], "evidence": first})
        return LLMResult(json.dumps(out), "fake")
