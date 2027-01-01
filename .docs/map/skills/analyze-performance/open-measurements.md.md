# `skills/analyze-performance/open-measurements.md`

Open performance questions that only later records can answer, each with its baseline and way of counting.

An evaluation round reads it first and closes the entries that are answerable. Open are whether agents' context pruning pays off, how often a user's start of a session still finds no spare, the baseline of the wait for the session picker, and whether the long event loop stalls of genai-host and the Pi service are gone; the entry on repeated transcript reads and the task board's time is closed with its result.

Consumes:
- `perf` benchmarks, reports and stored records
- Pi session files, for the pruning figures
- `.docs/evaluation.md` for the form of an entry

Provides:
- Per question its state, count method, baseline, earliest answer date and result
- For event loop stalls: the causes found, the query over `loop.stall` records and how to find what a remaining stall waits for

Facts:
- The pruning entry depends on a change in the separate `pi-context-prune` repository
- The spare entry counts from the later of two releases, the app's and the factory's, which act separately
- Browser baselines on dev need the dev backend restarted by the user
- The stall entry is answerable only after a deploy, a run of deploy/install-systemd-service.sh for the new CPU weight and a replaced Pi service

## Directory

- [`skills/analyze-performance/`](../analyze-performance.md)
