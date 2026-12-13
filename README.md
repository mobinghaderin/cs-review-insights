# Critical Strike Review Insights

Turns real Google Play reviews of **Critical Strike** (Vertigo Games) into a **verified report** a game team can act on, and **measures whether the team actually uses it**.

```
reviews ─► free rule (short praise) ─► Claude, batched ─► verify ─► report (Markdown + HTML)
                                                          │              │
                                                          ▼              └─► 👍 / 👎 / 🎫 per insight
                                                   quality checks                    │
                                                                                     ▼
                                                              usage tracking: used? useful? accurate? worth it?
```

## The data (real)
`data/critical_strike_reviews.json`: **740 public Google Play reviews**, newest first, phone, **13 Oct to 12 Dec 2026**.
Collected from the public Play Store page. Reviewer names were removed; only text, stars, date and "helpful" votes are kept.
`python -m review_insights fetch --app com.critical.strike2` refreshes it with `google-play-scraper`, which also returns app versions.

**What the data showed before any AI** (plain counting, see `tests/` and the commands below):
- **59% of reviews (436 / 740) are short 4-5★ praise** ("good game", "nice"). A free rule labels these, so **Claude only sees 304 reviews**: about 60% fewer API calls.
- Among the **179 reviews rated 1-3★**, the most common complaints are **pay-to-win (~50 mentions) and ads (~42)**, followed by performance, matchmaking against much higher levels, and bots.
- The most-agreed-with review (**245 "helpful" votes**) is about pay-to-win and nerfs to upgraded items. The helpful votes are a signal of how many players share a complaint, so the report shows them.
- Some complaints are for **marketing, not developers**: several players say the store ads showed a different game. The categories route these to the right team.

## What the report found (Claude, 15 Nov to 12 Dec 2026)
See [`example_report.md`](example_report.md).
- **Pay-to-win is the #1 issue**: the main complaint in 20 reviews, 14 of them high severity, with **339 helpful votes** from other players.
- **Ads are close behind**: the main issue in 19 reviews ("so many ads", constant purchase pop-ups).
- **Feature and control requests are the fastest-growing issue**: up 200% to 12 reviews, climbing from 1 to 5 a week over the last four weeks. Quotes point at map selection being removed and auto-aim/auto-shoot.
- **Misleading store ads**: a small but all-high-severity group, routed to marketing.

Counts move by a review or two between runs (an earlier run had pay-to-win at 21), because the model labels a few borderline reviews differently each time. The ranking stayed the same.

## Categories
Built from reading the real reviews, each owned by a team:
`pay_to_win`, `ads`, `pricing_payments`, `matchmaking`, `balance_nerfs`, `performance_stability`, `account_login`, `controls_features`, `bug`, `misleading_marketing`, `content_sensitivity`, `praise`, `other`. Definitions are in [`review_insights/models.py`](review_insights/models.py).
Each review gets one **main** issue plus up to two **also mentioned** issues, because real reviews often say "ads + pay-to-win + matchmaking" in one breath.

## Design choices
| Choice | Why |
|---|---|
| **Free rule before the LLM** | Most reviews are "good game". There's no reason to pay a model for those. Short 4-5★ reviews *with* complaint words ("to many add", 5★) still go to Claude. |
| **Cheap model for bulk, stronger model for audit + summary** | Set by `CLASSIFY_MODEL` / `STRONG_MODEL`. |
| **Strict output contract** | Fixed categories, JSON validation, and one retry for skipped or invalid items. A review is **never silently dropped**. |
| **"Fast, but verified"** | 1) Evidence check: the quote must exist in the review. 2) Rating check: catches contradictions like real review "good" with 1★. 3) Audit: a stronger model re-labels a random sample, and agreement is tracked. Flagged labels never appear as quotes. |
| **Summary written only from computed numbers** | The LLM gets counts, trends, helpful votes and verified quotes, and is told not to invent anything. |
| **Prompt-injection aware** | Reviews are untrusted input, and there's a test for a review that tries to steer the labeller. |
| **Zero required dependencies** | The Claude API is called with `urllib`, tracking uses SQLite, the server uses `http.server`. Easy to deploy (e.g. Cloud Run + Cloud Scheduler). |

## Measuring real usage
`python -m review_insights serve` gives each teammate a personal link (`/report/1?u=ayse`), and every insight has 👍 / 👎 / 🎫 buttons. `python -m review_insights metrics` then answers:

| Question | Metric |
|---|---|
| **Is it used?** | Weekly active users, report open rate |
| **Is it useful?** | 👍 rate per insight, **insights turned into tickets**, most-disliked categories (where to improve next) |
| **Is it accurate?** | Accuracy, precision and recall against **human labels**; check-flag rate; audit agreement |
| **Is it worth it?** | LLM cost per 1,000 reviews, latency, estimated hours saved (the time-per-review assumption is configurable) |

There is **no usage data yet**. These numbers start when real people use the reports. Nothing here is simulated.

## Accuracy
`data/eval_labels.csv` holds **100 real reviews** with a human-approved label each:
- **23 labelled independently by me** (`label_source = human`).
- **77 labelled with an assistant's suggestions, then reviewed and corrected by me** (`label_source = assisted`).

Assisted labels can lean toward what a model would say, so `eval` reports accuracy **separately for each group**. If Claude scores much higher on the assisted rows than on the independent ones, the assisted labels are biased.
Labelling was genuinely ambiguous for about 1 in 10 reviews (e.g. "auto aim… 0 skills… borderline pay to win"), so `eval` also reports **lenient accuracy**: correct if the human label is the main issue *or* one of the "also mentioned" issues.
```bash
python -m review_insights eval                     # Claude
python -m review_insights eval --offline           # keyword baseline, for comparison
```
| Labeller | Strict accuracy (100) | Independent human rows (23) | Assisted rows (77) |
|---|---|---|---|
| Keyword baseline | 67% | 70% | 66% |
| **Claude Haiku 5.5** | **95%** (lenient 97%) | 95.7% | 94.8% |

- The free rule labelled 10 of the 100 and got all 10 right. Claude got 94.4% of the 90 it labelled.
- The two label groups score almost the same, so the assisted labels did not flatter Claude.
- The remaining errors are genuinely ambiguous reviews ("5 stars when gyroscope is added": praise or a feature request?) and the overlap between `pay_to_win`, `controls_features` and `balance_nerfs`. That's where the category definitions should be sharpened next.

**How it got from 30% to 95%.** The first real run scored 30%. The breakdown showed 72 of 90 reviews landing in `other`, which is what the code uses when it cannot read the model's answer. So it was a pipeline bug, not model quality: batches of 25 produced answers that were cut off at the output limit, and the incomplete JSON was lost. Fixes: batches of 10, recovery of every complete item from a cut-off answer, retries in smaller batches, a failure log, and an `unclassified` count in `eval`, all covered by regression tests. A second real-world fix: newer models reject the `temperature` parameter, so it was removed (also tested).

The output also shows accuracy for the free rule vs the LLM separately, per-category precision and recall, and the most common confusions.

## Run it
```bash
python -m review_insights analyze --offline --audit 0     # keyword baseline, no API key
export ANTHROPIC_API_KEY=...                              # optional: PRICE_IN_PER_MTOK / PRICE_OUT_PER_MTOK for cost
python -m review_insights analyze                         # Claude labels + audit + summary
python -m review_insights serve                           # http://127.0.0.1:8000/report/1?u=yourname
python -m review_insights metrics
```
The report covers the last 28 days vs the 28 days before (`--days` changes it), with an 8-week trend per issue. That suits about 80 public reviews a week. With full Play Console exports a weekly period makes sense.

## Limitations
- The public page shows a sample of recent reviews, not all of them, and not the app version. Play Console exports or `fetch` would fix both.
- The keyword baseline is deliberately simple; it exists to give Claude a number to beat.
- Reviews in Hindi, Tagalog, Malay, Spanish and Chinese appear in the data. Claude handles them, but the gold set is mostly English.

## Project layout
```
review_insights/
  classify.py   free rule, prompt, batching, JSON contract, retry
  verify.py     evidence + rating checks, sampled audit
  report.py     period comparison, 8-week trend, priorities, Markdown/HTML with feedback buttons
  tracking.py   SQLite usage, quality and cost metrics
  server.py     serves reports, records views and feedback
  evaluate.py   label sheet, accuracy, precision/recall, confusions
  llm.py        Claude client (stdlib) with retries, keyword baseline
  sources.py    Google Play fetch, JSON load/save
tests/          13 offline tests using real review texts
```

## Next steps inside a studio
- Post the report to **Slack**, with 👍/👎 as Slack buttons, so feedback happens where the team works.
- Add **Discord** and support tickets as sources, and join with analytics (BigQuery) to check, for example, whether "pay-to-win" complaints rise after a weapon release.
- Alert when a category spikes after a release or a new ad campaign (`misleading_marketing`).

---
Built by Seyedmobin (Mobin) Ghaderinasab · [LinkedIn](https://www.linkedin.com/in/mobinghaderinasab) · [AI agents portfolio](https://github.com/mobinghaderin/ai-agents-portfolio)
