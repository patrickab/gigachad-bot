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
| `browser.*` | what the user waits for in the page, see [The web page](#the-web-page) | web page |
| `bench.*` | benchmark runs | benchmarks |
| `sample.machine` | every 10 s the machine's load, disk, processes by kind and agents, all in `detail` | one backend per machine |
| `sample.loop` | about every 10 s: the lag of the event loop | genai-host, Pi service |
| `sample.agents` | about every 10 s: each agent session with a Pi process and its state | Pi service |

- **Never recorded**: user text, paths, queries, secrets. A `name` is a route template, method, action, message type or phase, and `detail` holds only such values, ids, numbers and flags
- One record per event: `at` (its end), `instance` (`production`, `dev`, `preview`, `agent`: caused by an agent's browser outside a preview), `commit`, `area`, `name`, `ms`, `bytes`, `count`, `outcome`, `trace`, `detail`. `perf/store.py` adds `date` and `source`
- Model time stands only in `model.*`: a request's `ms` leaves out the model time it awaited
- Cost of recording: about 25 µs of CPU per request (0.1 to 0.5 % of a data route, about 3.5 % of `/healthz`), 4 to 5 µs per socket message
- A process records only when its entry starts recording and knows its instance. The launchers (`run-backend.sh`, `run-genai-host.sh`, `run-pi-engine.sh`) and previews set `GIGACHAD_PERF_INSTANCE`; tests, commands and agents' shells record nothing

## The web page

The app's page and the phone UI record; share and presentation pages record nothing. The page sends its records to `POST /api/perf/records`, and the backend stores them like its own.

| Area | What | Limits |
|---|---|---|
| `browser.interaction` | `<interaction>.<step>`, e.g. `open_session.first`: from the key press or click to the paint of that step | dropped when the page gets hidden, or after 60 s (`send`: 10 min) |
| `browser.long_frame` | frames of 50 ms or more, with the longest script where it is one of the app's own | the 20 longest a minute |
| `browser.frames` | new and dropped frames while an answer streams (`stream`) or something scrolls (`scroll`) | one per kind, surface and size class a minute |
| `browser.slow_input` | key and pointer events and clicks that took 100 ms or more until the next paint | the 20 longest a minute |
| `browser.memory` | used JS heap, DOM nodes, age of the page | every 10 minutes while visible |
| `browser.socket` | messages of the data layer's WebSockets, EventSources and streamed replies, per type and cause | not the terminal and Neovim sockets |

- Records say what was in front (`surface`), the `device` (`phone`: a page under `/m`; `app`: the desktop app; `desktop`: a browser) and, where something is countable, a size class. Names only, as everywhere
- Once recording is on, every request of the data layer carries `X-Trace-Id` and `X-Page`; the backend's `http.request` record takes `cause`, device, surface and size from the latter. Images and EventSources cannot be marked
- `cause` is a rule of time, no proof: `user` while a running interaction marks requests, or at most 1 s after a key press, click or touch; else `background`
- Agents' browsers (`navigator.webdriver` or `HeadlessChrome`) are stored as instance `agent`, previews stay `preview`. Without `--instance`, `perf.report` and `perf.follow` leave out both; `--trace` shows every instance
- Missing where the browser lacks the API, without estimate: long frames (Long Animation Frames), slow inputs (Event Timing), the heap (Chromium only). The Linux app's WebKitGTK is not Chromium
- A very busy minute keeps the worst long frames and slow inputs only: their counts and sums are then too low
- Dropped frames are judged by the display rate read from the frames themselves: a minute that drops nearly every second frame passes for a display of half the rate
- Records leave about every 30 s while the page is idle. A failed sending is lost, a full buffer (1,000) drops the oldest, and a page that gets hidden sends only the first 200 reliably
- Cost: `recording_ms` of an interaction is the helper's own main thread time, meant to stay below 1 ms (headless Chrome, dev build: median 0.2 ms, at most 0.9 ms per step)

Reading interactions:

- A failed or abandoned action leaves no record of the steps it did not reach
- Requests that begin after the content of the last step is committed are not part of the interaction
- A message sent into a running turn is not a `send`
- The file and tab pickers usually record no `preview`: they open on a mounted folder and on the tab in front, which have none
- On the phone:
  - In a chat, `send.own_message` ends when the message stands there as sent, not at its dimmed preview
  - `open_file` starts from list rows only, not from links in a canvas or transcript; `open_board` only from Factory in the navigation
  - Surfaces: new session `start`, list of canvases `workbench`, wave `task`, single file `document`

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

## Reports over time

- `perf/reports/` holds what the scheduled performance rounds measured and changed, `perf/reports/factory/` the same for the agent factory's cost and run time
- Per round, under one timestamp (local time in the file name, the title also names UTC, which the records use): `-analysis.md` (key waits against the last round, regressions, findings) and `-optimization.md` (before and after per change, what was rejected and why). Read the latest pair before you measure or optimize: compare only figures of the same machine and kind of instance

## Find a bottleneck

Run from a checkout or release. All days are UTC.

1. **Rank**: `uv run python -m perf.report --instance production`
   - It opens with the user's three longest waits; [`--browser`](#what-the-user-felt) shows what the user felt instead
   - The last 7 days, by total time and by p95, each against the period before (`--from`, `--to`)
   - `--against-commit <commit>` compares with that commit's records instead, without a change of totals: the periods differ in length
   - `+-bytes` compares bytes per event, so a figure measured or sent more often does not count as grown
   - The `load` column marks a p95 that is at least 1.5 times the p95 without the events under load: it comes from the machine, not the code
   - The machine counts as loaded from a `cpuStalledShare` of 0.3 in the agent factory's samples, which exist only while the factory runs; an event without a sample counts as not loaded
2. **Narrow**: add `--area` (includes the areas below it) and `--name` (part of a name). `--browser` takes `--name`, but neither `--area` nor `--trace`
3. **Look inside one action**: `--trace <id>` lists its records of all processes in order, with their `detail`
   - The id is the answer's `X-Trace-Id` header, or the `trace` of a record ([load the data](#load-the-data)); a slow interaction's record leads to the server's work for it

### How to read the figures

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

### What the user felt

`uv run python -m perf.report --browser --instance production`, about 60 lines:

| Table | Shows |
|---|---|
| Waits by p95 | per interaction step: count, p50, p95, change, the split, the size class with the worst p95 |
| Requests and socket messages a minute | per route or message type and cause; `unmarked` requests carry no `X-Page`. Only minutes with a page open count |
| Smoothness | per surface: long frames, share of frames dropped (`dropped / (frames + dropped)`), worst scripts |
| Slow inputs | per event and surface: input delay and processing |
| Memory | heap and DOM nodes by age of the page |

The split gives each part's share of an interaction's whole time, from the records of its trace:

| Part | Holds |
|---|---|
| `model` | waits for a model |
| `engine` | `engine.call`, `pi.call` and the Pi service's `session` steps, without model time |
| `backend` | the rest of the server's records |
| `network` | the time requests were under way in the page (`request_ms`) minus the server's time in them |
| `page` | what is left |

- Browser and server clocks are never compared, so the split is an estimate: server work beyond the paint is cut off
- `request_ms` is missing where the browser has not reported all requests of a step, e.g. `send.first_output` while its stream still runs. Network then counts as `page`; the column shows `-` when no wait of the row has it
- The process starts behind an answer ([`commands`, `process_spawn`, `agent_ready`](#how-to-read-the-figures)) count only when they lie within a request of the trace. One that happens to lie inside another, longer request still counts as engine; a first message that waited for the process counts through `prompt_sent`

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
| `page` | what the page itself records while a headless browser goes through its interactions, on desktop and phone | needs `agent-browser` and an instance that records, for a preview also `--backend`, `--page` and `--plans-repo`; fails when an expected record is missing; makes its own content and removes it; costs a little model use |

- All but `bundle_size` need a running backend: `--instance` (default `dev`), for a preview also `--backend URL`
- `page` records no `bench.page`: its results are the page's `browser.*` records, of instance `agent` (`preview` in a preview). It prints one browser report per device
  - The backend must record into the same folder (`GIGACHAD_PERF_DIR`) as the command reads
  - For a preview, `bash factory/preview.sh plans <page URL>` first; it names the copy for `--plans-repo`, and `--page` takes the page URL
  - Compare only runs of the same kind of frontend: a development build is slower, and compiles a page at its first visit
- Against a preview, `session_start` shows no start with a spare (previews keep none) and `open_session` needs `--thread`
- The records carry the commit of the measured checkout, so `perf.report --area bench --against-commit <commit>` compares two

One benchmark is a vitest file and records nothing: what a frame batch of streamed events costs the browser's main thread in a long agent session. From `src/frontend`, no backend needed:

```bash
NODE_ENV=production npx vitest bench --run features/pi/__tests__/streaming.bench.tsx
```

- It prints p50 and p95 ms per batch, text deltas and tool updates apart, in total and for the reducer (`applyThreadEvents`) alone, for a short, a long and two special long transcripts
- `long minus short` is what the transcript's length costs: the most an optimization of it could save
- An upper bound of the script time, to compare commits and not to read the absolute cost: the app's build applies the React Compiler, vitest does not. It runs in Node on jsdom, so the browser's layout and paint are missing
- Other work on the machine can more than double the figures: compare the medians of several runs at a similar, low load average, which the output shows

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

**Web page**: a new interaction is a name in `InteractionName` and its last step in `LAST_STEPS` (`src/frontend/lib/perf/interactions.ts`), plus the two calls. The backend needs no change.

```ts
import { cancelInteraction, interactionPainted, startInteraction } from "@/lib/perf"

startInteraction("open_file", { key: path })  // while the click or key press is handled
useEffect(() => { if (text !== null) interactionPainted("open_file", "shown", { key: path }) }, [text, path])
cancelInteraction("open_file")                // the content will not come
```

- `key` tells two targets apart and is never recorded; calls without a running interaction do nothing
- The newest running interaction marks the requests; `handOutTrace(name)` moves that to an older one. A new session on the phone calls it for `send`, between creating the session and sending the message
- A view names itself with `showSurface` from an effect, and streaming with `setStreaming`
- A new picker passes its `kind`; a preview that loads by itself calls `useReportPreview`, else the opening is never recorded
- A new stream client is counted only if it opens through `openWebSocket` or `openEventSource` of `lib/client/streams/transports.ts`

What surprises:

- In Bun, a child spawned without `env` still inherits `GIGACHAD_PERF_INSTANCE`, although recording removed it: pass `env: process.env`
- TypeScript's `measure` records a cancellation as `error`: record a cancelled call with `record`
- A loop stall's `ms` is up to 50 ms long, the watcher's tick
- A crash or kill can lose about the last second, and in Python the running minute's tallies
- Recording never raises or blocks: what does not fit in the buffer or cannot be written is dropped, not retried, and the loss is logged
