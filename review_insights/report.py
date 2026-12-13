"""Turn labels into a period report (default 28 days): what changed, what matters most, real player quotes."""
from __future__ import annotations

import html
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta

from .llm import LLMResult
from .models import CATEGORIES, Classification, Review

SEVERITY_WEIGHT = {"low": 1, "medium": 2, "high": 3}
# Categories that describe problems someone can act on. Praise/other are counted, not ranked.
ACTIONABLE = [c for c in CATEGORIES if c not in ("praise", "other")]
TREND_WEEKS = 8


@dataclass
class Insight:
    key: str                 # stable id used for feedback, e.g. "2026-12-12:ads"
    category: str
    count: int               # reviews where this is the main issue (this period)
    previous_count: int      # same, previous period
    mentions: int            # reviews that mention it as a secondary issue (this period)
    share_of_negative: float # share of this period's 1-3 star reviews
    high_severity: int
    helpful_votes: int       # Google Play "helpful" votes on these reviews: how many players agree
    priority: int
    trend: list[int] = field(default_factory=list)   # weekly counts, oldest -> newest
    quotes: list[dict] = field(default_factory=list)

    @property
    def change(self) -> str:
        if self.previous_count == 0:
            return "new" if self.count else "–"
        return f"{(self.count - self.previous_count) / self.previous_count * 100:+.0f}%"


@dataclass
class Report:
    period_start: str
    period_end: str
    n_reviews: int
    n_negative: int
    avg_rating: float
    insights: list[Insight]
    praise_count: int
    flagged: int
    rule_labelled: int
    trend_weeks: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["insights"] = [i.__dict__ | {"change": i.change} for i in self.insights]
        return d


def _in(r: Review, start: date, end: date) -> bool:
    return start <= date.fromisoformat(r.date) <= end


def build_report(reviews: list[Review], labels: list[Classification], days: int = 7, end: str | None = None) -> Report:
    end_d = date.fromisoformat(end) if end else max(date.fromisoformat(r.date) for r in reviews)
    start_d = end_d - timedelta(days=days - 1)
    prev_start, prev_end = start_d - timedelta(days=days), start_d - timedelta(days=1)
    lab = {c.review_id: c for c in labels}
    cur = [r for r in reviews if _in(r, start_d, end_d) and r.id in lab]
    prev = [r for r in reviews if _in(r, prev_start, prev_end) and r.id in lab]
    negative = [r for r in cur if r.rating <= 3]
    prev_counts = Counter(lab[r.id].category for r in prev)

    # Weekly windows ending at end_d, oldest first, for the trend line.
    weeks = [(end_d - timedelta(days=7 * k + 6), end_d - timedelta(days=7 * k)) for k in range(TREND_WEEKS - 1, -1, -1)]

    insights = []
    for cat in ACTIONABLE:
        rows = [r for r in cur if lab[r.id].category == cat]
        mentions = sum(1 for r in cur if cat in lab[r.id].also)
        if not rows and not mentions:
            continue
        sev = [lab[r.id].severity for r in rows]
        # Only quotes that passed every check, most severe and most agreed-with first, no duplicates.
        clean = sorted((r for r in rows if not lab[r.id].flags),
                       key=lambda r: (-SEVERITY_WEIGHT[lab[r.id].severity], -r.helpful, r.rating))
        seen, quotes = set(), []
        for r in clean:
            ev = lab[r.id].evidence.strip()
            if ev and ev.lower() not in seen:
                seen.add(ev.lower())
                quotes.append({"text": ev, "rating": r.rating, "helpful": r.helpful, "date": r.date})
        insights.append(Insight(
            key=f"{end_d.isoformat()}:{cat}", category=cat, count=len(rows), previous_count=prev_counts.get(cat, 0),
            mentions=mentions, share_of_negative=round(len(rows) / len(negative), 3) if negative else 0.0,
            high_severity=sev.count("high"), helpful_votes=sum(r.helpful for r in rows),
            priority=sum(SEVERITY_WEIGHT[s] for s in sev) + mentions,
            trend=[sum(1 for r in reviews if r.id in lab and _in(r, a, b) and lab[r.id].category == cat) for a, b in weeks],
            quotes=quotes[:3],
        ))
    insights.sort(key=lambda i: (-i.priority, -i.helpful_votes))
    return Report(
        period_start=start_d.isoformat(), period_end=end_d.isoformat(), n_reviews=len(cur), n_negative=len(negative),
        avg_rating=round(sum(r.rating for r in cur) / len(cur), 2) if cur else 0.0, insights=insights,
        praise_count=sum(1 for r in cur if lab[r.id].category == "praise"),
        flagged=sum(1 for r in cur if lab[r.id].flags),
        rule_labelled=sum(1 for r in cur if lab[r.id].labeled_by == "rule"),
        trend_weeks=[b.strftime("%d %b") for _, b in weeks],
    )


SUMMARY_PROMPT = """You write a 4-6 sentence summary of Google Play reviews for a mobile game studio.
The data covers the period given in "period" ("period_days" long), compared with the same length before it.
Describe it as "the last N days", never as "this week". Use ONLY the statistics and quotes provided.
Do not invent numbers, causes or features. Note that "main_issue_in" counts reviews of any rating.
Say which 2-3 issues matter most in this period and why (volume, severity, helpful votes, weekly trend),
then give one concrete next step for the team that owns each. Plain text, no markdown."""


def write_summary(report: Report, llm, model: str) -> LLMResult:
    stats = {
        "period": [report.period_start, report.period_end],
        "period_days": (date.fromisoformat(report.period_end) - date.fromisoformat(report.period_start)).days + 1,
        "reviews": report.n_reviews,
        "negative_reviews_1_to_3_stars": report.n_negative, "avg_rating": report.avg_rating,
        "weeks": report.trend_weeks,
        "issues": [{"category": i.category, "meaning": CATEGORIES[i.category], "main_issue_in": i.count,
                    "also_mentioned_in": i.mentions, "change_vs_previous_period": i.change,
                    "high_severity": i.high_severity, "helpful_votes": i.helpful_votes, "weekly_trend": i.trend,
                    "example_quotes": [q["text"] for q in i.quotes[:2]]} for i in report.insights[:6]],
    }
    # Generous limit: newer models may spend part of the budget before writing; 600 tokens came back empty.
    res = llm.complete(model, SUMMARY_PROMPT, json.dumps(stats, ensure_ascii=False), max_tokens=3000)
    report.summary = res.text.strip()
    if not report.summary:
        print(f"WARNING: the summary came back empty (stop_reason: {res.stop_reason or 'unknown'}); report written without it")
    return res


def _spark(trend: list[int]) -> str:
    bars = "▁▂▃▄▅▆▇█"
    top = max(trend) or 1
    return "".join(bars[min(7, round(v / top * 7))] for v in trend)


def to_markdown(report: Report) -> str:
    out = [f"# Critical Strike Google Play reviews: {report.period_start} to {report.period_end}", "",
           f"**{report.n_reviews} reviews** ({report.n_negative} rated 1-3★) · average **{report.avg_rating}★** · "
           f"{report.praise_count} praise ({report.rule_labelled} labelled by rule, no LLM call) · "
           f"{report.flagged} labels flagged by checks", ""]
    if report.summary:
        out += ["## Summary", report.summary, ""]
    out += ["## Issues by priority", "",
            f"| # | Issue | Main issue | Also mentioned | vs previous period | High severity | Helpful votes | Last {TREND_WEEKS} weeks |",
            "|---|---|---|---|---|---|---|---|"]
    for n, i in enumerate(report.insights, 1):
        out.append(f"| {n} | {i.category} | {i.count} | {i.mentions} | {i.change} | {i.high_severity} | "
                   f"{i.helpful_votes} | `{_spark(i.trend)}` {i.trend[-1]} |")
    for i in report.insights:
        out += ["", f"### {i.category}: {CATEGORIES[i.category]}"]
        for q in i.quotes:
            votes = f", {q['helpful']} found helpful" if q["helpful"] else ""
            out.append(f"> \"{q['text']}\" ({q['rating']}★, {q['date']}{votes})")
    return "\n".join(out) + "\n"


def to_html(report: Report, report_id: int, base_url: str = "") -> str:
    """HTML version with feedback buttons. Clicks go to the tracking server (server.py)."""
    e = html.escape

    def btn(i: Insight, value: str, label: str) -> str:
        return f'<a class="b" href="{base_url}/feedback?r={report_id}&i={e(i.key)}&v={value}">{label}</a>'
    rows = "".join(
        f"<tr><td>{n}</td><td><b>{e(i.category)}</b><br><small>{e(CATEGORIES[i.category])}</small></td>"
        f"<td>{i.count}</td><td>{i.mentions}</td><td>{e(i.change)}</td><td>{i.high_severity}</td><td>{i.helpful_votes}</td>"
        f"<td title='{', '.join(map(str, i.trend))}'>{_spark(i.trend)}</td>"
        f"<td>{''.join('<q>' + e(q['text']) + '</q>' for q in i.quotes[:2])}</td>"
        f"<td>{btn(i, 'up', '👍')} {btn(i, 'down', '👎')} {btn(i, 'actioned', '🎫 ticket')}</td></tr>"
        for n, i in enumerate(report.insights, 1))
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Review report {report.period_end}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:.5rem;vertical-align:top;text-align:left}}
q{{display:block;color:#555;font-size:.9em;margin:.2rem 0}}.b{{text-decoration:none;border:1px solid #ccc;border-radius:6px;padding:2px 6px;white-space:nowrap}}</style>
</head><body><h1>Critical Strike: Google Play reviews</h1>
<p>{e(report.period_start)} to {e(report.period_end)} · <b>{report.n_reviews}</b> reviews ({report.n_negative} rated 1-3★) ·
average <b>{report.avg_rating}★</b> · {report.flagged} labels flagged by checks</p>
{f'<h2>Summary</h2><p>{e(report.summary)}</p>' if report.summary else ''}
<h2>Issues by priority</h2><table><tr><th>#</th><th>Issue</th><th>Main</th><th>Also</th><th>vs prev</th><th>High</th>
<th>Helpful votes</th><th>{TREND_WEEKS} weeks</th><th>Player quotes</th><th>Was this useful?</th></tr>
{rows}</table></body></html>"""
