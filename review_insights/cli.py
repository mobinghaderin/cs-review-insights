"""Command line entry point:  python -m review_insights <command> --help"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import sources
from .classify import classify_reviews
from .evaluate import evaluate, load_labeled, write_label_sheet
from .llm import AnthropicClient, FakeLLM
from .report import build_report, to_html, to_markdown, write_summary
from .tracking import Tracker, format_metrics
from .verify import audit, run_checks

CLASSIFY_MODEL = os.environ.get("CLASSIFY_MODEL", "claude-haiku-5-5")   # cheap model for bulk labelling
STRONG_MODEL = os.environ.get("STRONG_MODEL", "claude-sonnet-5-5")      # audit + summary


def _llm(args):
    return FakeLLM() if args.offline else AnthropicClient()


def cmd_fetch(args):
    reviews = sources.fetch_google_play(args.app, count=args.count, lang=args.lang, country=args.country)
    sources.save_json(reviews, args.out)
    print(f"Saved {len(reviews)} reviews to {args.out}")


def cmd_analyze(args):
    llm, tracker = _llm(args), Tracker(args.db)
    reviews = sources.load_json(args.input)
    print(f"Classifying {len(reviews)} reviews with {'fake model' if args.offline else CLASSIFY_MODEL}…")
    labels, calls = classify_reviews(reviews, llm, CLASSIFY_MODEL)
    lost = sum("unclassified" in c.flags for c in labels)
    if lost:
        print(f"WARNING: {lost} reviews could not be read from the model's answers (see debug/failed_batches.jsonl)")

    checks = run_checks(labels, reviews)
    agreement = None
    if args.audit:
        agreement, disagreements, audit_calls = audit(labels, reviews, llm, STRONG_MODEL, args.audit)
        calls += audit_calls
        print(f"Audit: {agreement:.0%} agreement on {min(args.audit, len(reviews))} sampled reviews")
    print(f"Checks: {checks.evidence_failed} evidence not found, {checks.inconsistent} rating mismatches "
          f"({checks.flag_rate:.0%} flagged; flagged labels are kept out of quotes)")

    report = build_report(reviews, labels, days=args.days)
    calls.append(write_summary(report, llm, STRONG_MODEL))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = tracker.log_run("analyze", calls, len(reviews), checks.flag_rate, agreement)
    stem = f"report-{report.period_end}-run{run_id}"
    (out / f"{stem}.labels.json").write_text(json.dumps([c.to_dict() for c in labels], ensure_ascii=False, indent=2), encoding="utf-8")
    md_path, html_path = out / f"{stem}.md", out / f"{stem}.html"
    md_path.write_text(to_markdown(report), encoding="utf-8")
    report_id = tracker.log_report(run_id, report.period_end, report.n_reviews, len(report.insights), str(md_path), str(html_path))
    html_path.write_text(to_html(report, report_id), encoding="utf-8")
    print(f"Report #{report_id}: {md_path}  (top issue: {report.insights[0].category if report.insights else 'none'})")


def cmd_eval(args):
    llm, tracker = _llm(args), Tracker(args.db)
    reviews, gold, skipped, label_sources = load_labeled(args.labeled)
    if not reviews:
        raise SystemExit(f"No labelled rows in {args.labeled}. Fill in the gold_category column first.")
    if skipped:
        print(f"Note: {skipped} rows have no gold_category yet and are skipped.")
    res = evaluate(reviews, gold, llm, CLASSIFY_MODEL, label_sources)
    res["model"] = "fake (keyword baseline)" if args.offline else CLASSIFY_MODEL
    tracker.log_run("eval", res.pop("calls"), res["n"])
    tracker.log_eval(res["model"], res["n"], res["accuracy"], res["per_category"])
    print(json.dumps(res, indent=2))


def cmd_label_sheet(args):
    n = write_label_sheet(sources.load_json(args.input), args.out, args.n)
    print(f"Wrote {n} real reviews to {args.out}. Fill in gold_category with one of the categories in the README.")


def cmd_metrics(args):
    m = Tracker(args.db).metrics(args.days)
    print(json.dumps(m, indent=2) if args.json else format_metrics(m))


def cmd_serve(args):
    from .server import serve
    serve(Tracker(args.db), args.host, args.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="review_insights", description="Turn player reviews into a verified weekly report.")
    p.add_argument("--db", default="usage.db", help="SQLite file for usage tracking")
    sub = p.add_subparsers(required=True)

    f = sub.add_parser("fetch", help="Download recent Google Play reviews (needs google-play-scraper)")
    f.add_argument("--app", required=True, help="Play Store package id, from the app's Play Store URL (?id=...)")
    f.add_argument("--count", type=int, default=300)
    f.add_argument("--lang", default="en")
    f.add_argument("--country", default="us")
    f.add_argument("--out", default="data/critical_strike_reviews.json")
    f.set_defaults(func=cmd_fetch)

    a = sub.add_parser("analyze", help="Classify, verify and write the weekly report")
    a.add_argument("--input", default="data/critical_strike_reviews.json")
    a.add_argument("--out", default="reports")
    a.add_argument("--days", type=int, default=28, help="Report period; earlier periods of the same length are the comparison")
    a.add_argument("--audit", type=int, default=20, help="How many reviews the strong model re-checks (0 = off)")
    a.add_argument("--offline", action="store_true", help="Use the keyword fake instead of Claude")
    a.set_defaults(func=cmd_analyze)

    e = sub.add_parser("eval", help="Accuracy against hand-labelled reviews")
    e.add_argument("--labeled", default="data/eval_labels.csv")
    e.add_argument("--offline", action="store_true")
    e.set_defaults(func=cmd_eval)

    ls = sub.add_parser("label-sheet", help="Sample real reviews into a CSV for a person to label (gold set)")
    ls.add_argument("--input", default="data/critical_strike_reviews.json")
    ls.add_argument("--n", type=int, default=100)
    ls.add_argument("--out", default="data/eval_labels.csv")
    ls.set_defaults(func=cmd_label_sheet)

    m = sub.add_parser("metrics", help="Is it used, useful, accurate and worth it?")
    m.add_argument("--days", type=int, default=28)
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_metrics)

    s = sub.add_parser("serve", help="Serve reports and record views and feedback")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
