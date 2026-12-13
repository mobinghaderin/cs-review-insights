"""Measure whether the tool is used, useful, accurate and worth its cost.

Four questions, four tables:
- Is it used?      events  (report views, by person, per week)
- Is it useful?    events  (👍/👎 per insight, and insights that became tickets)
- Is it accurate?  evals + runs (accuracy on a hand-labelled set, check failure rate, audit agreement)
- Is it worth it?  runs    (tokens, cost, latency, reviews processed vs time saved)
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL, model TEXT,
  n_items INTEGER, llm_calls INTEGER, input_tokens INTEGER, output_tokens INTEGER,
  cost_usd REAL, latency_s REAL, flag_rate REAL, audit_agreement REAL);
CREATE TABLE IF NOT EXISTS reports (
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, run_id INTEGER REFERENCES runs(id),
  period_end TEXT, n_reviews INTEGER, n_insights INTEGER, md_path TEXT, html_path TEXT);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, user TEXT NOT NULL,
  type TEXT NOT NULL CHECK (type IN ('report_view', 'feedback_up', 'feedback_down', 'actioned')),
  report_id INTEGER REFERENCES reports(id), insight_key TEXT);
CREATE TABLE IF NOT EXISTS evals (
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, model TEXT, n INTEGER, accuracy REAL, per_category TEXT);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
"""

# Prices are per million tokens. Set them from Anthropic's pricing page for the model you use;
# they default to 0 so the tool never shows a made-up cost.
PRICE_IN = float(os.environ.get("PRICE_IN_PER_MTOK", "0"))
PRICE_OUT = float(os.environ.get("PRICE_OUT_PER_MTOK", "0"))
# Assumption used for the "time saved" estimate: how long a person needs to read and tag one review.
MANUAL_SECONDS_PER_REVIEW = float(os.environ.get("MANUAL_SECONDS_PER_REVIEW", "30"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Tracker:
    def __init__(self, path: str = "usage.db"):
        self.path = path
        with closing(self._conn()) as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    # ---------- writes ----------
    def log_run(self, kind: str, calls: list, n_items: int, flag_rate: float | None = None,
                audit_agreement: float | None = None) -> int:
        tin = sum(c.input_tokens for c in calls)
        tout = sum(c.output_tokens for c in calls)
        cost = round(tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT, 4)
        model = ",".join(sorted({c.model for c in calls})) or None
        with closing(self._conn()) as c, c:
            cur = c.execute(
                "INSERT INTO runs (ts, kind, model, n_items, llm_calls, input_tokens, output_tokens, cost_usd,"
                " latency_s, flag_rate, audit_agreement) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), kind, model, n_items, len(calls), tin, tout, cost,
                 round(sum(x.latency_s for x in calls), 2), flag_rate, audit_agreement))
            return cur.lastrowid

    def log_report(self, run_id: int, period_end: str, n_reviews: int, n_insights: int, md_path: str, html_path: str) -> int:
        with closing(self._conn()) as c, c:
            return c.execute(
                "INSERT INTO reports (ts, run_id, period_end, n_reviews, n_insights, md_path, html_path) VALUES (?,?,?,?,?,?,?)",
                (_now(), run_id, period_end, n_reviews, n_insights, md_path, html_path)).lastrowid

    def log_event(self, user: str, type_: str, report_id: int | None = None, insight_key: str | None = None,
                  ts: str | None = None) -> None:
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO events (ts, user, type, report_id, insight_key) VALUES (?,?,?,?,?)",
                      (ts or _now(), user.strip().lower() or "anonymous", type_, report_id, insight_key))

    def log_eval(self, model: str, n: int, accuracy: float, per_category: dict) -> None:
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO evals (ts, model, n, accuracy, per_category) VALUES (?,?,?,?,?)",
                      (_now(), model, n, accuracy, json.dumps(per_category)))

    def report_path(self, report_id: int) -> str | None:
        with closing(self._conn()) as c:
            row = c.execute("SELECT html_path FROM reports WHERE id = ?", (report_id,)).fetchone()
            return row["html_path"] if row else None

    # ---------- reads ----------
    def metrics(self, days: int = 28) -> dict:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        with closing(self._conn()) as c:
            q = lambda sql, *a: c.execute(sql, a).fetchall()
            one = lambda sql, *a: c.execute(sql, a).fetchone()

            weekly = q("SELECT strftime('%Y-W%W', ts) AS week, COUNT(DISTINCT user) AS users,"
                       " SUM(type = 'report_view') AS views FROM events WHERE ts >= ? GROUP BY week ORDER BY week", since)
            reports = one("SELECT COUNT(*) AS n FROM reports WHERE ts >= ?", since)["n"]
            viewed = one("SELECT COUNT(DISTINCT report_id) AS n FROM events WHERE type = 'report_view' AND ts >= ?", since)["n"]
            fb = one("SELECT SUM(type = 'feedback_up') AS up, SUM(type = 'feedback_down') AS down,"
                     " COUNT(DISTINCT CASE WHEN type = 'actioned' THEN insight_key END) AS actioned"
                     " FROM events WHERE ts >= ?", since)
            insights_total = one("SELECT COALESCE(SUM(n_insights), 0) AS n FROM reports WHERE ts >= ?", since)["n"]
            insights_rated = one("SELECT COUNT(DISTINCT insight_key) AS n FROM events WHERE type LIKE 'feedback_%' AND ts >= ?", since)["n"]
            down_by_cat = q("SELECT substr(insight_key, instr(insight_key, ':') + 1) AS category, COUNT(*) AS n FROM events"
                            " WHERE type = 'feedback_down' AND ts >= ? GROUP BY category ORDER BY n DESC LIMIT 3", since)
            runs = one("SELECT COUNT(*) AS n, COALESCE(SUM(n_items), 0) AS items, COALESCE(SUM(cost_usd), 0) AS cost,"
                       " AVG(latency_s) AS latency, AVG(flag_rate) AS flag_rate, AVG(audit_agreement) AS audit"
                       " FROM runs WHERE kind = 'analyze' AND ts >= ?", since)
            last_eval = one("SELECT model, n, accuracy, ts FROM evals ORDER BY id DESC LIMIT 1")

        up, down = fb["up"] or 0, fb["down"] or 0
        items = runs["items"] or 0
        return {
            "window_days": days,
            "used": {
                "weekly_active_users": [dict(r) for r in weekly],
                "reports_published": reports,
                "reports_opened": viewed,
                "open_rate": round(viewed / reports, 2) if reports else None,
            },
            "useful": {
                "thumbs_up": up, "thumbs_down": down,
                "useful_rate": round(up / (up + down), 2) if up + down else None,
                "insights_turned_into_tickets": fb["actioned"] or 0,
                "share_of_insights_rated": round(insights_rated / insights_total, 2) if insights_total else None,
                "most_disliked_categories": [dict(r) for r in down_by_cat],
            },
            "accurate": {
                "last_eval": dict(last_eval) if last_eval else None,
                "avg_check_flag_rate": round(runs["flag_rate"], 3) if runs["flag_rate"] is not None else None,
                "avg_audit_agreement": round(runs["audit"], 3) if runs["audit"] is not None else None,
            },
            "worth_it": {
                "analysis_runs": runs["n"], "reviews_processed": items,
                "llm_cost_usd": round(runs["cost"] or 0, 2),
                "cost_per_1000_reviews": round((runs["cost"] or 0) / items * 1000, 2) if items else None,
                "avg_run_latency_s": round(runs["latency"], 1) if runs["latency"] else None,
                "est_hours_saved": round(items * MANUAL_SECONDS_PER_REVIEW / 3600, 1),
                "assumption": f"{MANUAL_SECONDS_PER_REVIEW:.0f} s for a person to read and tag one review",
            },
        }


def format_metrics(m: dict) -> str:
    u, f, a, w = m["used"], m["useful"], m["accurate"], m["worth_it"]
    pct = lambda x: "n/a" if x is None else f"{x:.0%}"
    lines = [f"Usage metrics, last {m['window_days']} days", "",
             "IS IT USED?",
             f"  Reports published / opened: {u['reports_published']} / {u['reports_opened']} (open rate {pct(u['open_rate'])})"]
    lines += [f"  {r['week']}: {r['users']} active users, {r['views']} views" for r in u["weekly_active_users"]] or ["  No views yet"]
    lines += ["", "IS IT USEFUL?",
              f"  👍 {f['thumbs_up']}  👎 {f['thumbs_down']}  useful rate {pct(f['useful_rate'])}",
              f"  Insights turned into tickets: {f['insights_turned_into_tickets']}",
              f"  Share of insights that got any rating: {pct(f['share_of_insights_rated'])}"]
    if f["most_disliked_categories"]:
        lines.append("  Most 👎: " + ", ".join(f"{r['category']} ({r['n']})" for r in f["most_disliked_categories"]))
    ev = a["last_eval"]
    lines += ["", "IS IT ACCURATE?",
              f"  Last eval: {pct(ev['accuracy'])} on {ev['n']} hand-labelled reviews ({ev['model']})" if ev else "  No eval run yet",
              f"  Labels flagged by checks: {pct(a['avg_check_flag_rate'])}   Audit agreement: {pct(a['avg_audit_agreement'])}",
              "", "IS IT WORTH IT?",
              f"  {w['reviews_processed']} reviews in {w['analysis_runs']} run(s), LLM cost ${w['llm_cost_usd']}"
              + (f" (${w['cost_per_1000_reviews']} per 1,000)" if w['cost_per_1000_reviews'] is not None else ""),
              f"  Estimated time saved: {w['est_hours_saved']} h (assumes {w['assumption']})"]
    return "\n".join(lines)
