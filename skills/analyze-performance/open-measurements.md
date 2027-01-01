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

## How often does a user's start of a session still find no spare?

- State: open
- Count: the query below, over the `session` records of instance `production`: user starts per `detail.spare` with p50 and p95, and `agent_ready`
- Baseline: 29 Dec 22:52 UTC to 1 Jan, 16 user starts: 12 with a spare (p50 194, p95 486 ms), 4 without (218, 396, 588 and 8994 ms). `agent_ready`, 5 days: 3512 process starts, p50 619, p95 1778 ms ([report](../../perf/reports/2027-01-01-1135-optimization.md))
- Answerable from: seven days of normal use once the app's release is deployed and the factory release with the faster workspace opening and Pi start is promoted
- Result:

The two releases act separately: the announced start with the app's, the other two changes with the factory's. Count from the later of the two and name both dates.

```python
from datetime import UTC, date, datetime

import polars as pl

from perf.store import scan_records

since = datetime(2027, 1, 2, tzinfo=UTC)  # to judge: when both releases were out
records = scan_records(since.date(), date.today()).filter(
    pl.col("instance") == "production", pl.col("area") == "session", pl.col("at") >= since)
starts = records.filter(pl.col("name") == "start").with_columns(spare=pl.col("detail").str.json_path_match("$.spare"))
per_spare = starts.group_by("spare", "outcome").agg(
    starts=pl.len(), p50=pl.col("ms").median(), p95=pl.col("ms").quantile(0.95))
process_starts = records.filter(pl.col("name") == "agent_ready").select(
    starts=pl.len(), p50=pl.col("ms").median(), p95=pl.col("ms").quantile(0.95))
with pl.Config(tbl_rows=-1):
    print(per_spare.sort("spare").collect(), process_starts.collect())
```

How to judge it:

- `titled` starts are no user starts: leave them out. `preview` does not occur in production
- Leave the first start after a deploy or a factory promotion out, or list it apart
- The announcement works: clearly fewer than 4 of 16 starts have `none`
- `none`: no place counted, the preparation was not done when the message was sent, or the spare did not fit the model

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

## Are the event loop stalls of genai-host and the Pi service above 500 ms gone in normal use?

- State: open
- Count: the query below, over the `loop.stall` records of instance `production`: per day and process, number, number above 500 ms and longest
- Baseline: 2026-12-30 and 2026-12-31 until 16:20 UTC, table below
- Answerable from: one full day of normal use once the release with the stall fixes is deployed, `deploy/install-systemd-service.sh` has run for the new CPU weight and the new version has replaced the Pi service (only once no turn runs)
- Result:

| Day | Process | Stalls | Above 500 ms | Longest |
|---|---|---|---|---|
| 30 Dec | genai-host | 5 | 0 | 235 ms |
| 30 Dec | Pi service | 7 | 3 | 1543 ms |
| 31 Dec | genai-host | 57 | 4 | 1719 ms at its start, else 672 ms |
| 31 Dec | Pi service | 21 | 5 | 1789 ms |

Causes found on 31 Dec:

- Browser screenshots scaled on the loop: 49 of genai-host's 57 stalls fell into a running screenshot call
- Web pages converted on the loop: 4 stalls, among them all three of genai-host above 500 ms outside its start
- A synchronous read of `/proc/<pid>/cmdline`, which the kernel holds back while that process dumps core: the 1789 ms
- Long session files parsed in one piece: 230-295 ms at 44 MB, 1.2-2.3 s at 139 MB
- Too little CPU while agents' jobs overload the machine: 550-1157 ms at load 125 on 20 cores
- Found after the baseline: the Pi service wrote its event log and its running-turns record synchronously, and on the btrfs home a write can wait for the file system. The remedy is that these writes happen in the background
  - Seen on 31 Dec at 17:29:47 UTC: its main thread blocked 500 ms in the kernel's `handle_reserve_ticket` (btrfs reserving space), matching a recorded stall of 512 ms

After the baseline, so the table is not the worst case: on 31 Dec between 16:59 and 17:22 UTC, at load 32-73 on 20 cores, up to 48 % of the time waiting for disk and 9-27 GB of memory free, the Pi service stalled 3055, 3865, 3884 and 2433 ms. That disk writes caused these four is likely but not proven: nothing sampled the thread then.

`start` marks a stall in the first 30 s of its process, which is not normal use. Each record's `commit` tells which version its process ran.

```python
from datetime import date, timedelta

import polars as pl

from perf.store import scan_records

first_day = date(2026, 12, 30)  # to judge: the first full day after the conditions above
records = scan_records(first_day - timedelta(days=1), date.today()).filter(
    pl.col("instance") == "production", pl.col("name").is_in(["genai-host", "pi-service"]))
started = records.group_by("source").agg(started=pl.col("at").min())  # one source file name per process
stalls = (records.filter(pl.col("area") == "loop.stall", pl.col("date") >= first_day)
          .join(started, on="source")
          .with_columns(start=pl.col("at") - pl.col("started") < timedelta(seconds=30)))
per_day = (stalls.group_by("date", "name", "start")
           .agg(stalls=pl.len(), above_500=(pl.col("ms") > 500).sum(), longest_ms=pl.col("ms").max())
           .sort("date", "name", "start"))
long_stalls = (stalls.filter(pl.col("ms") > 500, ~pl.col("start"))
               .select(pl.col("at").dt.convert_time_zone("Europe/Berlin"), "name", "ms", "commit")
               .sort("at"))
with pl.Config(tbl_rows=-1):
    print(per_day.collect(), long_stalls.collect())
```

How to judge it:

- Gone: no stall above 500 ms outside a process's start
- For each one that stays, read the machine's load at its time (`sample.machine`, shown by `uv run --no-sync python -m perf.report --at "<Berlin time>"`): under overload, too little CPU is the likely cause
- A stall with no recorded call at its time points to a tool call of genai-host: date it with `perf.tool_calls` and the session files
- To see what a remaining stall waits for: every few milliseconds, sample `/proc/<pid>/task/<pid>/wchan` and the state in `/proc/<pid>/stat` of the service's main thread, and compare the times with the `loop.stall` records
  - State D names a kernel wait; state R a lack of CPU or the service's own work
