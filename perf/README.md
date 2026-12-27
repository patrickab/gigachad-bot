# perf

Records how long the app's work takes and how many bytes it moves, and answers where the time goes.

## What is recorded

| Area | What | By |
|---|---|---|
| `http.request` | each request, per route template | backend |
| `ws.sent` | socket messages, summed per type and minute | backend |
| `loop.stall` | the event loop blocked for 200 ms or more | backend, genai-host, Pi service |
| `child.git`, `child.factory` | git and factory commands | backend |
| `model.*` | waits for a model | backend, Pi service |
| `engine.call`, `pi.call`, `search` | engine methods, phases of a session search | genai-host, Pi service |
| `session` | the steps of starting a session | backend, Pi service |
| `bench.*` | benchmark runs | benchmarks |

- **Never recorded**: user text, paths, queries, secrets. A `name` is a route template, method, action, message type or phase, and `detail` holds only such values, ids, numbers and flags
- One record per event: `at` (its end), `instance` (`production`, `dev`, `preview`, `agent`: caused by an agent's browser outside a preview), `commit`, `area`, `name`, `ms`, `bytes`, `count`, `outcome`, `trace`, `detail`. `perf/store.py` adds `date` and `source`
- Model time stands only in `model.*`: a request's `ms` leaves out the model time it awaited
- Cost of recording: about 25 µs of CPU per request (0.1 to 0.5 % of a data route, about 3.5 % of `/healthz`), 4 to 5 µs per socket message
- A process records only when its entry starts recording and knows its instance. The launchers (`run-backend.sh`, `run-genai-host.sh`, `run-pi-engine.sh`) and previews set `GIGACHAD_PERF_INSTANCE`; tests, commands and agents' shells record nothing

## Where the data lie and for how long

One folder for all instances of the machine: `$GIGACHAD_PERF_DIR`, else `${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/perf`.

| Path | Holds | Kept |
|---|---|---|
| `raw/<day>/<process>-<pid>-<random>.jsonl` | lines as written, per process and UTC day | until the day is compacted |
| `days/date=<day>/records.parquet` | every record of a finished day | `perfDetailDays` days (default 90), at most 2 GiB in all, oldest removed first |
| `summary/date=<day>/summary.parquet` | count, p50, p95, p99, bytes, total time per instance, commit, area and name | for good |

- The one setting is `perfDetailDays` in the machine file ([packages/machine-settings](../packages/machine-settings/README.md))
- `uv run python -m perf.compact` turns days that ended at least 10 minutes ago into Parquet. The backend runs it at start and hourly. It takes no options: also `--help` runs it
- Raw files that arrive for a day whose records are already removed stay in `raw/`, named by every run in the backend's log

## Find a bottleneck

Run from a checkout or release. All days are UTC.

1. **Rank**: `uv run python -m perf.report --instance production`
   - The last 7 days, by total time and by p95, each against the period before (`--from`, `--to`)
   - `--against-commit <commit>` compares with that commit's records instead, without a change of totals: the periods differ in length
   - `+-bytes` compares bytes per event, so a figure measured or sent more often does not count as grown
   - The `load` column marks a p95 that is at least 1.5 times the p95 without the events under load: it comes from the machine, not the code
   - The machine counts as loaded from a `cpuStalledShare` of 0.3 in the agent factory's samples, which exist only while the factory runs; an event without a sample counts as not loaded
2. **Narrow**: add `--area` (includes the areas below it) and `--name` (part of a name)
3. **Look inside one action**: `--trace <id>` lists its records of all processes in order, with their `detail`
   - The id is the answer's `X-Trace-Id` header, or the `trace` of a record ([load the data](#load-the-data))

How to read the figures:

- `ms` of an event stream ends at its first byte, and it has no `bytes`
- HTTP `bytes` are counted after compression, socket `bytes` before it
- `(no route)` covers what no route matched: UI files, preflights, requests refused before routing
- `session` `prompt_sent` contains `process_spawn` and `agent_ready`, or their rest, only as far as the first message waited for the process: never add the three up
  - A session without a spare starts its process behind the answer: usually under the start's trace, before or beside the first message
  - The `engine.call` and `pi.call` of `commands` from that start last as long as the process start, though no user waits for them
- A command of an extension that itself waits for a model stands in `pi.call`
- `child.git` and `child.factory` time the command, not its success: `outcome` is `ok` also for a refusal or for a non-zero exit of a git run that allows it
- `model.completion` of a streamed answer runs until its last part, including the time the reader takes between parts
- The model time of deep research is not recorded
- `session` `start` is what the user waits for. `detail.spare` says whether a prepared session was used, else why not:
  - `none`: none ready, or the one there fits neither folder nor model
  - `titled`, `preview`: no spare is taken for such a start
  - `outdated`: the instruction files changed since it was prepared
  - `changed`: the folder's settings resolve differently now, or the spare was touched
  - `failed`: taking it over failed
  - A failed start has outcome `error` and no `thread`; `spare` is missing when it failed before the reason was known

## Follow a figure over time

```bash
uv run python -m perf.follow --area http.request --name "GET /api/threads/{thread_id}" --instance production
```

- `--area` and `--name` exactly as the report prints them
- `--figure` `p50|p95|p99|count|bytes|total|bytes-per-event` (default `p95`), `--by day|week`, `--from`, `--to` (default the last 30 days)
- A line marked `JUMP` (a change by a factor of 1.3) names the new commits behind it, or says there is none. Sums of partly covered days or weeks are not marked
- It reads the summaries, so it reaches beyond `perfDetailDays`. Percentiles of several commits or instances are an average weighted by count, close to the real one: give `--instance` for a clean series

## Load the data

```python
from datetime import date

import polars as pl

from perf.store import scan_records, scan_summary

records = scan_records(date(2026, 12, 1), date(2026, 12, 7))  # LazyFrame, both days included
slowest = (
    records.filter(pl.col("area") == "session", pl.col("name") == "start")
    .with_columns(spare=pl.col("detail").str.json_path_match("$.spare"))
    .sort("ms", descending=True)
    .select("at", "ms", "spare", "trace")
    .head(10)
    .collect()
)
```

- `uv run python` from the repository root. `detail` is JSON text
- A record with `count` above 1 holds sums in `ms` and `bytes`: leave it out of percentiles
- `scan_summary` gives the daily summaries, also of days whose records are gone

## Benchmarks

`uv run python -m perf.bench.<name>` measures one wait or size on demand, prints a table and records it as `bench.<name>`. `--help` lists the options.

| Name | Measures | Note |
|---|---|---|
| `session_start` | a new session until its agent is ready | creates sessions and deletes them again |
| `open_session` | the reads that show a long session | read-only |
| `search` | the search over all sessions | read-only |
| `factory_views` | the first read of the factory's Plans view and task board | read-only |
| `bundle_size` | script bytes each page of the static build loads at first | needs `npm --prefix src/frontend run build`; no backend |

- All but `bundle_size` need a running backend: `--instance` (default `dev`), for a preview also `--backend URL`
- Against a preview, `session_start` shows no start with a spare (previews keep none) and `open_session` needs `--thread`
- The records carry the commit of the measured checkout, so `perf.report --area bench --against-commit <commit>` compares two

## Add a measurement

`area` is namespaced, `name` comes from a fixed set. The rules of [What is recorded](#what-is-recorded) hold.

**Python**: app code imports `lib.foundation.perf`, never `perf.recorder`, else a worktree can load the main checkout's copy.

```python
from lib.foundation.perf import measure, record

with measure("index", "rebuild") as detail:  # an exception records `error`, a cancellation `cancelled`
    detail["files"] = rebuild()
record("index", "hit", bytes=size)
```

- `tally(area, name, bytes)` for frequent events: one record per minute
- `model_wait("model.<kind>", name)` for a wait for a model, so that the request's own time leaves it out. `measure` does not subtract it
- Do not change a `detail` map after passing it to `record`: it is read at the next write, about a second later

**TypeScript**: depend on `"perf": "workspace:*"`.

```ts
import { measure, record } from "perf";

await measure("index", "rebuild", () => rebuild(), { source: "startup" });
record({ area: "index", name: "hit", bytes: size });
```

- A new process calls `start_recording` / `startRecording` once in its entry, and its launcher exports the instance
- Both recorders write the same format: change `recorder.py`, `recorder.ts` and the columns in `store.py` together
- The TypeScript recorder's tests are `genai-host/test/perfRecorder.test.ts`: the gates run no test file inside `perf/`

What surprises:

- In Bun, a child spawned without `env` still inherits `GIGACHAD_PERF_INSTANCE`, although recording removed it: pass `env: process.env`
- TypeScript's `measure` records a cancellation as `error`: record a cancelled call with `record`
- A loop stall's `ms` is up to 50 ms long, the watcher's tick
- A crash or kill can lose about the last second, and in Python the running minute's tallies
- Recording never raises or blocks: what does not fit in the buffer or cannot be written is dropped, not retried, and the loss is logged
