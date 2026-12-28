---
name: analyze-performance
description: How to measure gigachad's performance and find what makes it slow, heavy or stuttering, from the records and benchmarks of `perf/`. Read it before you analyze, improve or judge the speed or data use of any part of gigachad-bot.
---

# Analyzing gigachad's performance

`perf/README.md` (from the repository root) is the reference: what is recorded, every command, how to read a figure. Read its "Find a bottleneck" and "How to read the figures" first. This skill adds where to look per part of the app, what is known, and what misleads.

## A round

These steps hold for a round, an evaluation of the area as a whole such as a weekly one, not for every small question this skill is read for. Terms, verdicts and the form of an entry: [.docs/evaluation.md](../../.docs/evaluation.md).

1. At the start: read [open-measurements.md](open-measurements.md)
2. Answer each entry that is answerable by now, and close it with its result and verdict
3. At the end: add there what a later round has to measure. The report holds no list of its own for the next round, it links there

## Pick the section

Read only the one that fits:

| The concern | Section |
|---|---|
| Starting a session, worktrees, spare sessions | [sections/session-start.md](sections/session-start.md) |
| Opening, scrolling or streaming a session or chat, stutter, memory | [sections/conversation.md](sections/conversation.md) |
| Alt+A and the other pickers, search | [sections/search.md](sections/search.md) |
| Bytes sent, polling, repeated reads | [sections/data-transfer.md](sections/data-transfer.md) |
| Slow routes, engine calls, blocked event loops | [sections/backend.md](sections/backend.md) |
| Plans view, task board, factory commands and waits | [sections/factory.md](sections/factory.md) |
| Page load, script size | [sections/bundle.md](sections/bundle.md) |

## Where to start without a section

| Question | Command |
|---|---|
| What does the user wait for? | `uv run python -m perf.report --browser --instance production` |
| What costs the server most? | `uv run python -m perf.report --instance production` |
| Since when is it slow? | `uv run python -m perf.follow --area <area> --name <name> --instance production` |
| Which part of one action is slow? | `uv run python -m perf.report --trace <id>` |
| Which single events were slowest, and how busy was the machine? | `uv run python -m perf.report --slowest --area http.request --instance production` |
| What ran at a given time (Europe/Berlin)? | `uv run python -m perf.report --at "YYYY-MM-DD HH:MM"` |

- In a worktree run `uv run --no-sync`: a plain `uv run` replaces its small `.venv` with a full copy of 0.5 GB
- Rank first, then narrow. Never print raw records or whole days: load them with `perf.store` and aggregate
- Slow code or a busy machine: read the `load` column, then `--slowest` or `--at`, before you blame code. This machine often runs many agents
- Slower over weeks: `perf.follow --by week`. Slower the longer the page is open: the memory table of `--browser`
- Production is what the user feels. Preview records come from sample data and reviews: they show that a figure is recorded, not how fast the app is

## Measure a change

1. Take the figure before the change, with its count. Fewer than about 20 events are an anecdote: say so
2. Change one thing, then measure the same way: same data, same instance, similar load (`uptime`)
3. Compare p50 and p95, and the first run apart from the later ones, which are cached
4. Report before, after, count, how it was measured, and the lines of code added
5. No measured gain: revert it. The user rejects modest gains that cost significant complexity

- What a page shows, on desktop and phone: `perf.bench.page` drives a headless browser through the interactions. Its needs stand in `perf/README.md`. Compare only runs against the same kind of frontend, dev or built
- Benchmarks add records to the shared folder. For a trial set `GIGACHAD_PERF_DIR` to a temporary folder, but not for `perf.bench.page`: it reads what the backend recorded
- They run from a git checkout or worktree. In an export without `.git` pass `--repo` or `--folder` where offered
- They cannot measure production: its backend answers 401 without a Tailscale identity. Use its records instead
- Over localhost, dev shows only the sessions of the local identity, a handful: too few to judge search or lists
- Nothing recorded for your question: add a measurement (`perf/README.md`, "Add a measurement") before you guess

## Keep it current

A baseline in a section is dated and holds for its commit only: measure again before you compare with it. When you settle something a later analysis would repeat, a new baseline or an idea ruled out by measurement, change the section's line instead of adding one.
