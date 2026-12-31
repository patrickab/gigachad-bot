# Open measurements: performance

Questions that only later records can answer. Form and duties of a round: [`.docs/evaluation.md`](../../.docs/evaluation.md).

## Does the new pruning pay off?

- State: open
- Count: by hand from the Pi session files, see "How to count" below
- Baseline: in the seven days before, 871 of 5157 turns began with a prune, 1006 prunes (table below); cost per turn and lookups per prune unknown: not measured
- Answerable from: 2027-01-03 13:47 UTC, seven days after the change
- Result:

Since 2026-12-27 14:47 CET (13:47 UTC) agents prune their context right after the answer instead of at the start of the next turn (`~/git/pi-context-prune`, commit `54560e65`). Sessions opened before that keep the old pruning until their `/reload`.

Compare seven days after with seven days before, in all sessions.

| Figure | Seven days before |
|---|---|
| Turns that began with a prune | 871 of 5157 |
| Wait that added to those turns | 12.7 s p50, 24.1 s p90 |
| Prunes | 1006, of them 157 in the middle of a turn |
| Raw tokens per prune | 24k p50 |
| Summary per prune | 516 tokens p50 |
| Cost per turn | not measured: measure both sides |
| Lookups of pruned results (`context_tree_query`) per prune | not measured: measure both sides |

How to count (the left column: on 2026-12-27 at 12:18 and 12:28 UTC):

- Source: all `*.jsonl` below `~/.pi/agent/sessions` and `~/.local/state/gigachad-bot/**/sessions` changed in the last seven days, each real path once, by the entries' `timestamp`
- A turn is a message of role `user`. It began with a prune when `context_prune` is among the tool calls of the first assistant message after it, looked for in the next three messages
- Wait: from the user message to the `timestamp` of that assistant message
- A prune is a `custom_message` entry `context-prune-summary` with `details.ownSummary`. In the middle of a turn: more than three other tool calls since the last user message
  - The new prunes after an answer would fall under this too: count those behind an entry `context-prune-note` separately
- Tokens are characters / 4: the arguments and result texts of the pruned calls (`details.toolCallRefs`), and the entry's `content` for the summary

How to judge it:

- Paid off: hardly any turn still begins with a prune, while cost per turn and lookups per prune did not rise
- Many more lookups mean that agents prune too early or summarize too little
- The factory's orchestrators prune too: a change of their cost since that time is not the work of `factory-lean` alone
- What to adjust: `PRUNE_NOTICE_FIRST_TOKENS` (10k) and `PRUNE_NOTICE_STEP_TOKENS` (5k) in `src/reminder.ts` of that repository

## What is the baseline of the key wait Alt+A?

- State: open
- Count: `uv run --no-sync python -m perf.bench.page`, then `uv run --no-sync python -m perf.report --browser --instance agent --name picker_sessions`
- Baseline: unknown: dev records no browser figures until its backend is restarted ([analysis](../../perf/reports/2026-12-27-1523-analysis.md), F1)
- Answerable from: one run of the benchmark after the user restarted the dev backend (`run.sh`)
- Result:

## Are the bursts of `pi.call` gone and the task board at ~330 ms without the reverted cache?

- State: closed
- Count: `uv run --no-sync python -m perf.bench.factory_views` (task board) and the query below (`pi.call` per hour)
- Baseline: task board 574 ms p50 / 725 ms p95, 5 runs, 2026-12-27, commit `9c2f708c56`; transcript reads 12-18k per hour, up to 57k, per Pi service, period not reported
- Answerable from: 2026-12-28 02:17 UTC
- Result: transcript reads (`pi.call`, `sessions.transcript`) 24k on 2026-12-30 against 572k on 2026-12-27, whole days: the bursts are gone; task board 194 ms p50 / 199 ms p95, 5 runs, dev instance, commit `493aa472f6`; verdict `keep`, the cache stays reverted and nothing is reopened ([analysis](../../perf/reports/2026-12-31-1712-analysis.md), 2026-12-31)

The bursts came from summaries of sessions without an activity marker, which were never cached: those sessions leave the 24 h listing by the time above. A cache for them was built and reverted ([optimization report](../../perf/reports/2026-12-27-1523-optimization.md), "Removed or rejected"). If the bursts stay or the task board does not drop, reopen it.

- Further baselines: task board 604 / 648 ms at `170e2c0945` ([analysis](../../perf/reports/2026-12-27-1523-analysis.md), F4 and F5); `waves.list` with the cache went from 345 to 0 Pi calls and from 0.76 to 0.33 s

```python
from datetime import date

import polars as pl

from perf.store import scan_records

records = scan_records(date(2026, 12, 27), date.today())
hourly_calls = (records.filter(pl.col("area") == "pi.call", pl.col("name") == "sessions.transcript")
                .group_by(pl.col("at").dt.truncate("1h"), "instance").agg(pl.col("count").sum())
                .sort("at").collect().tail(48))
with pl.Config(tbl_rows=-1):  # polars elides the middle rows by default
    print(hourly_calls)
```
