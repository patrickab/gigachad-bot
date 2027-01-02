# perf

Records how long the app's work takes, how many bytes it moves and what the machine was doing meanwhile, and answers where the time goes.

## What is recorded

| Area | What | By |
|---|---|---|
| `http.request` | each request, per route template | backend |
| `ws.sent` | socket messages, summed per type and minute | backend |
| `loop.stall` | the event loop blocked for 200 ms or more | backend, genai-host, Pi service |
| `db.query` | a database statement of 50 ms or more, named `<VERB> <table>` | backend |
| `db.wait` | a wait of 50 ms or more for a connection of the pool | backend |
| `child.git`, `child.factory` | git and factory commands | backend |
| `model.*` | waits for a model | backend, Pi service |
| `engine.call`, `pi.call`, `search` | engine methods, phases of a session search | genai-host, Pi service |
| `session` | the steps of starting a session | backend, Pi service |
| `browser.*` | what the user waits for in the page, see [The web page](#the-web-page) | web page |
| `bench.*` | benchmark runs | benchmarks |
| `sample.machine` | about every 10 s: load, pressure, memory, disk, processes by kind, agents | one backend per machine |
| `sample.loop` | about every 10 s: the lag of the process's event loop | backend, genai-host, Pi service |
| `sample.agents` | about every 10 s: each agent session with a Pi process and its state | Pi service |

- **Never recorded**: user text, paths, queries, secrets. A `name` is a route template, method, action, message type, phase or other fixed value, and `detail` holds only names, ids, numbers and flags, in samples also as nested lists and maps
- One record per event: `at` (its end), `instance` (`production`, `dev`, `preview`, `agent`: caused by an agent's browser outside a preview), `commit`, `area`, `name`, `ms`, `bytes`, `count`, `outcome`, `trace`, `detail`. `perf/store.py` adds `date` and `source`
- Model time stands only in `model.*`: a request's `ms` leaves out the model time it awaited
- Cost of recording: about 25 µs of CPU per request (0.1 to 0.5 % of a data route, about 3.5 % of `/healthz`), 4 to 5 µs per socket message
- A process records only when its entry starts recording and knows its instance. The launchers (`run-backend.sh`, `run-genai-host.sh`, `run-pi-engine.sh`) and previews set `GIGACHAD_PERF_INSTANCE`; tests, commands and agents' shells record nothing

### Samples

A `sample.*` record is a state, not an event: no `ms`, `bytes` or `trace`, everything in `detail`.

- It tells of the interval that ends at its `at`, of `detail.interval_ms` length: an event belongs to the first sample at or after its end, at most 15 s later
- A figure that could not be read is missing, never 0. The first reading of a process writes no sample
- Rankings, counts and comparisons leave samples out unless `--area sample` asks for them
- Which agents ran stands in `sample.machine` and `sample.agents` only, joined by the session `id` and time:
  - `sample.machine`: `id`, `role` (from the factory's records, else `session`), CPU and memory of every Pi agent process, idle ones too. A terminal Pi can lack an `id`
  - `sample.agents`: `id` and `state` as it is at `at`, not over the interval: `idle`, `waiting` (for the model), `thinking`, `writing`, `calling`, `tools` (a tool runs), `retrying`, `compacting`. The report shows `thinking`, `writing` and `calling` as `streaming`
- `sample.loop`: `max_lag_ms` and `mean_lag_ms`, by how much the loop's 50 ms ticks came late. Stalls count in it too
- `sample.machine` is written by the one backend that holds `machine-sample.lock` in the data folder, never by a preview's. It covers every instance on the machine, whatever `instance` the record carries

| `sample.machine` `detail` | Holds |
|---|---|
| `cores`, `load_1m`, `cpu_busy_ms` | `cpu_busy_ms` sums all cores, without idle and iowait |
| `cpu_stalled_share`, `memory_stalled_share`, `io_stalled_share` | 0 to 1 of the interval in which some work waited for it (`/proc/pressure`) |
| `memory_total_bytes`, `memory_available_bytes`, `swap_used_bytes` | levels at `at` |
| `swap_in_bytes`, `swap_out_bytes`, `disk_read_bytes`, `disk_write_bytes` | moved during the interval; disk: physical disks only |
| `kinds` | per process kind: `processes`, `cpu_ms`, `rss_bytes`, `read_bytes`, `write_bytes`, `read_call_bytes` (also from the page cache or a pipe) |
| `busiest_outside` | the 5 other programs with the most CPU, by program name only |
| `agents` | `id`, `role`, `cpu_ms`, `rss_bytes` |

The kinds are `backend`, `genai_host`, `pi_service`, `frontend`, `agent`, `agent_tools`, `factory_cli`, `factory`, `gates`, `git`, `docker`, `browser` and `outside`; which process counts where is decided in [`src/backend/machine_samples.py`](../src/backend/machine_samples.py).

### Database records

- Only statements and waits through the process-wide pool (`src/lib/storage/postgres_pool.py`): not `cursor.stream()`, server-side cursors or connections outside it, such as `LISTEN`
- Never the statement or its values. The table name comes from a simple pattern: `EXTRACT(... FROM column)` before the real `FROM` names the column
- `COMMIT`, `ROLLBACK`, `BEGIN` and savepoints are recorded too. A slow `BEGIN` also counts in the first statement's time
- `COPY` includes the time the caller takes to feed or read the rows; `db.wait` includes the pool's health check

### Cost of the samples and database records

| What | CPU | Size |
|---|---|---|
| `sample.machine` (20 cores, 23 to 24 agents) | 15 ms a sample at 800 to 880 processes, 20 to 30 ms at 1,300 to 1,440: about 0.15 % of one core | about 4.5 kB a record, 39 MB raw a day (calculated), about 5 MB compacted (extrapolated from 29 records) |
| the Pi service's two samples (microbenchmark, 15 agents) | about 34 µs a pair; not measured: the work per 50 ms tick, a live service | a day: 9.8 MB raw `sample.agents`, 1.8 MB `sample.loop` |
| `db.*` | about 1 µs per statement below the threshold | a record only from 50 ms on |

- Not measured: the cost of the backend's `sample.loop`, and the lag the sampling thread adds to that backend's event loop

## The web page

The app's page and the phone UI record; share and presentation pages record nothing. The page sends its records to `POST /api/perf/records`, and the backend stores them like its own.

| Area | What | Limits |
|---|---|---|
| `browser.interaction` | `<interaction>.<step>`, e.g. `open_session.first`: from the key press or click to the paint of that step | dropped when the page gets hidden, or after 60 s (`send`: 10 min) |
| `browser.long_frame` | frames of 50 ms or more, with the longest script where it is one of the app's own; not those the page slept through (250 ms or more of them not blocked) | the 20 longest a minute |
| `browser.frames` | new and dropped frames while an answer streams (`stream`) or something scrolls (`scroll`) | one per kind, surface and size class a minute |
| `browser.slow_input` | key and pointer events and clicks that took 100 ms or more until the next paint | the 20 longest a minute |
| `browser.memory` | used JS heap, DOM nodes, age of the page | every 10 minutes while visible |
| `browser.socket` | messages of the data layer's WebSockets, EventSources and streamed replies, per type and cause | not the terminal and Neovim sockets |

- Records say what was in front (`surface`), the `device` (`phone`: a page under `/m`; `app`: the desktop app; `desktop`: a browser) and, where something is countable, a size class. Names only, as everywhere
- The size class of a session counts the messages of user and agent, on desktop and phone alike. Older phone records count tool calls and every other transcript item too: do not compare their size classes
- Once recording is on, every request of the data layer carries `X-Trace-Id` and `X-Page`; the backend's `http.request` record takes `cause`, device, surface and size from the latter. Images and EventSources cannot be marked
- `cause` is a rule of time, no proof: `user` while a running interaction marks requests, or at most 1 s after a key press, click or touch; else `background`
- Agents' browsers (`navigator.webdriver` or `HeadlessChrome`) are stored as instance `agent`, previews stay `preview`. Without `--instance`, `perf.report` and `perf.follow` leave out both; `--trace` shows every instance
- Missing where the browser lacks the API, without estimate: long frames (Long Animation Frames), slow inputs (Event Timing), the heap (Chromium only). The Linux app's WebKitGTK is not Chromium
- A very busy minute keeps the worst long frames and slow inputs only: their counts and sums are then too low
- Slept frames are missing from long frames only from 2026-12-31 on: records of earlier commits hold them, so compare across that change only with them left out on both sides (`ms - blocking_ms >= 250`)
- Dropped frames are judged by the display rate read from the frames themselves: a minute that drops nearly every second frame passes for a display of half the rate
- Records leave about every 30 s while the page is idle. A failed sending is lost, a full buffer (1,000) drops the oldest, and a page that gets hidden sends only the first 200 reliably
- Cost: `recording_ms` of an interaction is the helper's own main thread time, meant to stay below 1 ms (headless Chrome, dev build: median 0.2 ms, at most 0.9 ms per step)

Reading interactions:

- A failed or abandoned action leaves no record of the steps it did not reach
- Requests that begin after the content of the last step is committed are not part of the interaction
- A message sent into a running turn is not a `send`
- A first message that had to wait for the repository setup question counts its `send`, like `new_session`, from the answer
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

## Factory records

What the agent factory did: one row per finished wave, task, agent, review and gate run, per message between its agents, and [what its reviews read and said](#reviews-and-translations). They are not performance records:

- They are **kept for good**: no age or size limit, and `perf.compact` never touches them. A wave the factory forgets stays here
- They lie apart, in `$GIGACHAD_FACTORY_RECORDS_DIR`, else `${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/factory-records`, readable by the user only. `GIGACHAD_PERF_DIR` does not move them
- `figures/` never holds user text, like the performance records. A table that may hold prompts, code or answers lies in `texts/`

**Export**: `uv run python -m perf.factory_export` (the backend runs it at start and hourly, never in a preview)

- It asks for what ended since 7 days before the newest stored wave; for everything with `--all`, when nothing is stored, or after the factory's release changed or a part failed
- What it cannot ask it skips with one line and exit 0: no factory installed, an action its release lacks, `GIGACHAD_DATABASE_URL` unset as by hand
- Any other failure leaves the stored rows whole and the other parts their turn, then exits non-zero
- An export that broke off, killed or failed, is made up for by the next one, which asks for everything; the texts of reviews are stored call by call, so it fetches only those still missing

**Read** through `perf.factory_records` only; the files are no interface:

```python
from perf.factory_records import WAVES, scan, sizes

scan(WAVES).collect()  # also TASKS, AGENTS, REVIEWS, GATES, MESSAGES
sizes()  # per table: rows, bytes, oldest and newest row, bytes_per_week
```

- Every row has `at` (when what it tells of ended; for `MESSAGES` when it was sent), `release` (the factory release that computed it) and `exportedAt`
- Join on `wave`, or on `task` (a task's id). Null means unknown, never 0
- `bytes_per_week` is the growth over the last 4 weeks, null for a table that does not reach back that far

### Reviews and translations

Reviews are kept to be judged and run again. The tables are declared in `perf.review_records` and read with the same `scan`:

| Table | One row per | Holds | From |
|---|---|---|---|
| `WORKSPACE_REVIEWS` | review of a workspace | model, cost, time, verdict, as `REVIEWS` for waves | factory |
| `REVIEW_FINDINGS` | finding, at the review that raised it | the finding; for waves also answers, settlements, ruling, point | factory |
| `REVIEW_TEXTS` | review that a reviewer ran | its prompt, patch and report | factory |
| `WORKSPACE_ROUNDS` | ended review round of a workspace | what the agent, the reviewer and the user made of its findings | app's database |
| `TRANSLATIONS` | translated round | request and raw answer of the cheap model, its cost and time | app's database |

- All but `WORKSPACE_REVIEWS` lie in `texts/`: they **contain prompts and code**
- **Deleting a session or a wave does not delete their rows here**, although its rounds and translations leave the database
- `finding_outcomes()` tells for every finding, of waves and workspaces alike, the last answer, settlement and ruling; null where nobody said anything
- Figures stand in the figure tables alone: join `REVIEW_TEXTS.id` and `REVIEW_FINDINGS.review` with the `id` of `REVIEWS` or `WORKSPACE_REVIEWS`
- A `tree` names the code a review judged. It lies in the git of the reviewed repository on this machine only, kept by the ref `refs/factory/reviewed/<tree>`: `git ls-tree -r <tree>`, `git show <tree>:<path>`. Reviews from before that ref existed may have lost theirs
- `TRANSLATIONS.commit` is the app's commit that stored the row; its schema named in `contract` is the one the answer had to fit
- `REVIEW_TEXTS` is by far the largest table and is stored split by the UTC day a review ended:
  - Select the columns you need: a query that names no text column, such as one for the ids, does not load the texts
  - Its `scan` reads when the query runs, not when `scan` is called. An `upsert` over several days is all or nothing per day only
  - Declare another table `is_split_by_day` only when it grows as fast and the `at` of a stored key never changes
- A text is fetched once; a finding, round or translation is written again only when it changed

### Tool calls

One row per tool call of every Pi session on this machine, those of the factory's agents and the user's alike. Declared in `perf.tool_calls`, which tells what each column means; how to analyze them: [skills/analyze-factory/sections/tools.md](../skills/analyze-factory/sections/tools.md).

| Table | Holds |
|---|---|
| `TOOL_CALLS` | who called what with which model, what the agent belonged to (supervisor, wave, plan, workspace, the user's session, the factory's commit), outcome, duration, sizes, how long the result stayed in context, estimated cost |
| `TOOL_CALL_TEXTS` | the arguments and, of a failed call, its text, each up to 2,000 characters. It **contains commands and code** |

- The hourly export reads the sessions that changed since the last run; `--all` reads every session (36 s for 8,690 sessions on 2026-12-30)
- 338,288 calls took 13 MB of figures and 48 MB of texts then
- Sizes and costs are estimates, see the module's head
- `perf.session_links` finds what an agent belonged to in the factory's own records. Only exact matches count, so null means unknown. The factory's commits are known since 2026-12-15
- When the table gained a column, the next export reads every session again by itself. The calls of an emptied session keep the row they have, without the new column

### Removing old tool output

`uv run python -m perf.session_cleanup` counts what it would remove from Pi's session files, with `--delete` it removes it **for good**. No service runs it: a scheduled task of the user does.

| Session | Emptied when | Failed calls |
|---|---|---|
| of the factory's agents | it last changed before the newest report in `perf/reports/factory/` with the heading `## Tool calls` | keep their output |
| any, also the user's | it was idle for 30 days | lose it too |

- The first rule leaves out:
  - a session whose id stands in that section of a report
  - a session of a wave, task or workspace the factory still has open. The clean-up asks the factory and stops before it removes anything when that fails
  - every architect's: a plan may give it another turn long after
- What stays: messages, reasoning, the tree, every call's name and success, arguments up to 200 characters, summaries of pruned output. The session still opens and resumes
- What goes: results with their images and diffs, long arguments, pi-context-prune's copies of results and the refs to them in summaries. After 30 idle days also the results of background jobs and long values that `codemode` scripts stored. A single `t3` in running text stays: it may be a name
- Every call is stored in `TOOL_CALLS` first. A stored agent's figures are never replaced by the smaller ones of its emptied session, nor a stored call by what that session still tells: `toolOutputRemovedAt` in the session's header separates the calls before the clean-up from later ones
- Its file is replaced as a whole and keeps its time; one that changes meanwhile is left alone. A session that cannot be processed is named at the end, with a non-zero exit
- pi-context-prune hides a pruned result only while its index has an entry for it: empty such an entry, never delete it

## Reports over time

- `perf/reports/` holds what the scheduled performance rounds measured and changed, `perf/reports/factory/` the same for the agent factory's cost and run time
- Per round, under one timestamp (local time in the file name, the title also names UTC, which the records use): `-analysis.md` (key waits against the last round, regressions, findings) and `-optimization.md` (before and after per change, what was rejected and why). Read the latest pair before you measure or optimize: compare only figures of the same machine and kind of instance
- Questions that only later records can answer lie in one place per area, not in the reports: [performance](../skills/analyze-performance/open-measurements.md), `skills/analyze-factory/open-measurements.md` for the factory. A report links there instead of keeping a list for the next round; the form is in [`.docs/evaluation.md`](../.docs/evaluation.md)

## Find a bottleneck

Run from a checkout or release. All days are UTC.

1. **Rank**: `uv run python -m perf.report --instance production`
   - It opens with the user's three longest waits; [`--browser`](#what-the-user-felt) shows what the user felt instead
   - The last 7 days, by total time and by p95, each against the period before (`--from`, `--to`)
   - `--against-commit <commit>` compares with that commit's records instead, without a change of totals: the periods differ in length
   - `+-bytes` compares bytes per event, so a figure measured or sent more often does not count as grown
   - The `load` column marks a p95 that is at least 1.5 times the p95 without the events under load: it comes from the machine, not the code
   - The machine counts as loaded from a CPU stalled share of 0.3 in a `sample.machine` record, whichever instance wrote it
   - The sample count of the header counts these records; an event without a sample counts as not loaded
2. **Narrow**: add `--area` (includes the areas below it) and `--name` (part of a name). `--browser` takes `--name`, but neither `--area` nor `--trace`
3. **Look inside one action**: `--trace <id>` lists its records of all processes in order, with their `detail`
   - The id is the answer's `X-Trace-Id` header, or the `trace` of a record ([load the data](#load-the-data)); a slow interaction's record leads to the server's work for it
   - It also tells the machine's state when its longest record ended
4. **Slowest single events**: `--slowest --area http.request` lists the 20 slowest, each with CPU, stalls and the two busiest kinds of processes at its end
   - Without `--area`, model calls of minutes lead the list
   - `--from`, `--to`, `--name` and `--instance` narrow it; previews and agents' browsers are left out by default
5. **What ran at a time**: `--at "2026-12-27 18:04"` (or with seconds), Europe/Berlin
   - Machine, processes by kind, busiest other programs, agents with role and state, lag of each event loop, and the 15 slowest events that ran within 15 s of it
   - Shows every instance; `--instance`, `--area` and `--name` narrow only the event list
   - A time the clock skipped in spring is refused; one that comes twice in autumn is read as the first

- `--at`, `--slowest`, `--trace` and `--against-commit` exclude each other; `--at` takes no `--from` or `--to`; `--browser` takes neither `--at` nor `--slowest`
- `--area sample` ranks nothing: it lists the samples with their counts. For their figures use `--at` or [load them](#join-records-with-the-samples)

### How to read the figures

- `--from` and `--to` are UTC days, as the files are cut there; the header names their Berlin range. Clock times of `perf.report` and `--at` are Europe/Berlin; `perf.follow` prints UTC days
- `no sample`: none within 15 s after the time
- The kinds of `sample.machine` mislead about short commands:
  - `git` and `factory_cli` are far too low: most such commands live under 10 s (5 minutes: 1,766 git commands recorded, 9 git processes sampled). Read `child.git` and `child.factory` for the backend's own commands
  - The CPU of a command that ended between two samples counts for the kind of the program that waited for it, e.g. `agent`, `factory`, `backend` or `gates`
  - A detached process that ended between two samples counts as `outside`, program `systemd`: a high `systemd` mostly means such processes, and which ones is unknown
  - A kind without a process at that moment is not listed, although one may have run in the interval
- `rss_bytes` counts shared memory once per process: kinds do not add up to the used memory. Their CPU adds up to about 98 % of `cpu_busy_ms`
- `ms` of an event stream ends at its first byte, and it has no `bytes`
- HTTP `bytes` are counted after compression, socket `bytes` before it
- `(no route)` covers what no route matched: UI files, preflights, requests refused before routing
- `session` `prompt_sent` contains `process_spawn` and `agent_ready`, or their rest, only as far as the first message waited for the process: never add the three up
  - A session without a spare starts its process behind the answer: usually under the start's trace, before or beside the first message
  - The `engine.call` and `pi.call` of `commands` from that start last as long as the process start, though no user waits for them
- A command of an extension that itself waits for a model stands in `pi.call`
- `pi.call` `context.injectOnce` (an injection with a `key`) and the `engine.call` `injectContext` around it end only once the session file holds the text, the price of ["exactly once"](../packages/harness-bridge/README.md)
  - A long one is no stall: in a running turn it lasts as long as the tool call under way (or the model's answer before it), and on an idle session it includes the agent process start
  - It blocks neither the agent nor another session: senders wait in the background, one after another per session
- `POST /api/internal/tools/threads/{thread_id}/workspace/preview/open` mixes two cases, so its median says little: a running preview answers at once, a stopped one is started first and takes many seconds. Count and compare the calls over about 2 s by themselves
- `child.git` and `child.factory` time the command, not its success: `outcome` is `ok` also for a refusal or for a non-zero exit of a git run that allows it
- `model.completion` of a streamed answer runs until its last part, including the time the reader takes between parts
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
- A sum (`bytes`, `total_ms`) is null where no record had a value. Summaries stored by older code hold 0 in `bytes` there

### Join records with the samples

The slowest requests of a day, the machine beside each, and the agents with their role and state:

```python
from datetime import date, timedelta

import polars as pl

from perf.store import scan_records

day = date(2026, 12, 27)  # a UTC day
reach = timedelta(seconds=15)
records = scan_records(day, day + timedelta(days=1))  # the samples of the last events lie in the next day


def samples(area, **fields):
    of_area = records.filter(pl.col("area") == area)
    return of_area.select("at", pl.col("detail").str.json_decode(pl.Struct(fields))).unnest("detail").sort("at")


agent_fields = {"id": pl.String, "role": pl.String, "cpu_ms": pl.Int64, "rss_bytes": pl.Int64}
machine = samples(
    "sample.machine",
    interval_ms=pl.Float64,
    cores=pl.Int64,
    cpu_busy_ms=pl.Float64,
    cpu_stalled_share=pl.Float64,
    agents=pl.List(pl.Struct(agent_fields)),
)
states = samples("sample.agents", agents=pl.List(pl.Struct({"id": pl.String, "state": pl.String})))
states = states.explode("agents").unnest("agents").drop_nulls("id")

events = (
    records.filter(pl.col("at").dt.date() == day, pl.col("area") == "http.request", pl.col("count") == 1)
    .filter(pl.col("instance") == "production")
    .select("at", "name", "ms", "trace")
    .sort("at")
)
# Each event with the first machine sample at or after its end, whichever instance wrote it
beside = events.join_asof(machine, on="at", strategy="forward", tolerance=reach)
slowest = beside.sort("ms", descending=True).head(10).with_columns(
    time=pl.col("at").dt.convert_time_zone("Europe/Berlin"),
    cpu_busy=pl.col("cpu_busy_ms") / (pl.col("interval_ms") * pl.col("cores")),
)
print(slowest.select("time", "name", "ms", "cpu_busy", "cpu_stalled_share").collect())

# Role, CPU and memory come from the machine's sample, the state from the Pi service's, joined by id
agents = slowest.select("at", "trace", "agents").explode("agents").drop_nulls("agents").unnest("agents").sort("at")
agents = agents.join_asof(states, on="at", by="id", strategy="forward", tolerance=reach, check_sortedness=False)
print(agents.select("trace", "id", "role", "state", "cpu_ms", "rss_bytes").collect())
```

## Benchmarks

`uv run python -m perf.bench.<name>` measures one wait or size on demand, prints a table and records it as `bench.<name>`. `--help` lists the options.

| Name | Measures | Note |
|---|---|---|
| `session_start` | a new session until its agent is ready | creates sessions and deletes them again |
| `open_session` | the reads that show a long session | read-only |
| `search` | the search over all sessions | read-only |
| `factory_views` | the first read of the factory's Plans view and task board | read-only |
| `bundle_size` | script bytes each page of the static build loads at first | needs `npm --prefix src/frontend run build`; no backend |
| `page` | what the page itself records while a headless browser goes through its interactions, on desktop and phone; with `--build` or `--only typing` also the wait per key press in a long session | needs `agent-browser` and an instance that records, for a preview also `--backend`, `--page` and `--plans-repo`; fails when an expected record is missing; makes its own content and removes it; costs a little model use |
| `canvas` | opening, drawing, undoing, selecting, dragging, erasing, panning and zooming on the drawing canvas, and opening and panning it on the phone, in static exports of the frontend, until the picture is on screen | needs `agent-browser`; makes its own canvases and removes them; `--trace FOLDER` keeps browser traces |

- All but `bundle_size` need a running backend: `--instance` (default `dev`), for a preview also `--backend URL`
- The run through the page records no `bench.page`: its results are the page's `browser.*` records, of instance `agent` (`preview` in a preview). It prints one browser report per device
  - The backend must record into the same folder (`GIGACHAD_PERF_DIR`) as the command reads
  - For a preview, `bash factory/preview.sh plans <page URL>` first; it names the copy for `--plans-repo`, and `--page` takes the page URL
  - Compare only runs of the same kind of frontend: a development build is slower, and compiles a page at its first visit
- `page --only typing` measures what a key press waits for in a session of 600 messages, in static exports that take turns, without the run through the page. With `--build` but without `--only` both are measured; without either, typing is left out
  - `uv run python -m perf.bench.page --only typing --build before=<checkout>/src/frontend/out --build after=<other checkout>/src/frontend/out --runs 10`; exports, `uv` and the app's backend as for `canvas` below
  - `hand` types 60 keys 100 ms apart, `burst` 387 keys 6 ms apart as a dictation tool does, each `idle` and while an answer streams (`stream`). The next key never waits for the page; `key gap` shows the pace the page really got
  - The streamed answer is a script of about 60,000 characters, put between the events of the page's thread socket; typing starts when 7,000 (`hand`) and 13,000 (`burst`) of them are there, and the rest is cut off after the last typing. An export that knows `item.appended` gets the new text alone, any other the whole answer each time; the output and the records name the form
  - `--cpu-slowdown 4` slows the page's CPU while it is typed into. At full speed this machine keeps up with a burst; slowed, keys queue up as in production. Such bursts differ several times over between runs: compare many runs, and the figures of one factor only
  - `--updates-at-once 4` holds the answer's updates back and sends four at the same moment, as a poor connection delivers them; the amount of text stays the same
  - It records `bench.page` as `typing.<case>.<figure>`, slowed as `typing_slowed_<factor>x.<case>.<figure>`, with updates at once as `typing_bunched_<count>.…` or `typing_slowed_<factor>x_bunched_<count>.…`, with long frames, key gap and machine load of the run in `detail`
  - A run takes about 1 minute per build, and one more that is not counted
- `canvas` compares builds in one call, in turn, so that machine load hits them alike. Build each version in a checkout of its own with `npm --prefix src/frontend run build`, then name the exports:
  - `uv run python -m perf.bench.canvas --build before=<checkout>/src/frontend/out --build after=<other checkout>/src/frontend/out`
  - `--action NAME` and `--canvas NAME`, both repeatable, measure only these; all actions on both canvases take about 1.5 minutes per run and build
  - A claimed app's backend stops when nothing comes through its preview gate for a while: during a long call, request `/preview-api/<port of --backend>/api/projects` at the gate, the origin of the app's address, about every 20 s
  - These requests do not keep the claim itself, which ends 30 minutes after the last claim, refresh or `browser` command on the app: in a longer call, refresh the app in between
  - For names of functions and components in a trace, make its export with `npx next build --no-mangling` in `src/frontend`. Take no figures from it
  - Without `--build` it measures the export of the checkout it runs from. In a factory worktree, call `.venv/bin/python` in place of `uv run python`: `uv` would rebuild the worktree's environment
  - Results are recorded under the commit of their build. One whose commit is not certain is only printed: built with uncommitted changes, changed or switched to another commit since, with a `.env` or `.env.local`, from a worktree (its `deepfocus-ambient` is a copy git does not check), or moved out of its checkout
- Against a preview, `session_start` shows no start with a spare (previews keep none) and `open_session` needs `--thread`
- The records carry the commit of the measured checkout (`canvas` and typing: of the build), so `perf.report --area bench --against-commit <commit>` compares two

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
- A state at a time, not an event, gets an area below `sample.` and no `ms`: reports then leave it out. Its `detail` may nest lists and maps
- `model_wait("model.<kind>", name)` for a wait for a model, so that the request's own time leaves it out. `measure` does not subtract it
- Do not change a `detail` map after passing it to `record`: it is read at the next write, about a second later

**TypeScript**: depend on `"perf": "workspace:*"`.

```ts
import { measure, record } from "perf";

await measure("index", "rebuild", () => rebuild(), { source: "startup" });
record({ area: "index", name: "hit", bytes: size });
```

- A new process calls `start_recording` / `startRecording` once in its entry, and its launcher exports the instance
- Both recorders write the same format, held by the cases in `record-cases.json`: change the cases, `recorder.py`, `recorder.ts` and the columns in `store.py` together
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
