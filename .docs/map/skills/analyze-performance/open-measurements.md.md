# `skills/analyze-performance/open-measurements.md`

Open performance questions that only later records can answer, each with its baseline and way of counting.

An evaluation round reads it first and closes the entries that are answerable: agents' context pruning, repeated transcript reads with the task board's time, and the wait for the session picker.

Consumes:
- `perf` benchmarks, reports and stored records
- Pi session files, for the pruning figures
- `.docs/evaluation.md` for the form of an entry

Provides:
- Per question its state, count method, baseline, earliest answer date and result

Facts:
- The pruning entry depends on a change in the separate `pi-context-prune` repository
- Browser baselines on dev need the dev backend restarted by the user

## Directory

- [`skills/analyze-performance/`](../analyze-performance.md)
