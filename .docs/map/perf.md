# `perf`

Records the app's timings, machine state, factory history and tool calls, and reports and benchmarks where time goes.

The measurements show which waits and sizes of the app are worth improving and how they change between commits. They lie outside the repository, in one folder per machine: raw lines per day, and for each compacted day a compressed file of records and one of daily summaries. A process of the app writes its own raw file once its start code turns recording on and names which instance of the app it is; without that nothing is recorded. Besides events, processes record samples, a state taken about every 10 seconds, such as the machine's load and processes, the lag of an event loop or which agent sessions run, so that a slow event can be explained by its moment.

A recorded call only appends to memory, and about once a second the lines go to the process's file of the current day; what cannot be written is dropped and counted. The backend's recorder is in Python and genai-host's in TypeScript, and `record-cases.json` holds example events both must write the same way. The backend also records what the browser page measured, and marks what an agent's browser caused with an instance of its own, except in a preview. Compaction, a command the backend starts regularly, turns each finished day's raw files into the two compressed files, deletes the raw files only after both are in place, and removes the records of days beyond an age or total size limit while their summaries stay. Reading merges raw lines and compacted records, so a caller asks for dates and need not know which form a day has.

On top of that, one report command ranks what took the most time, leaving samples out unless asked for, and another follows one figure over the commits; unless an instance is asked for, both leave out previews and agents' browsers, except that the report of one trace or one moment shows every instance. The parts they share lie in `report_parts.py`. To tell whether the machine was loaded, the ranking reads the machine samples. With `--at` or `--slowest` the report puts events beside the samples of their time, and with `--browser` it shows what the user felt instead: it splits each wait into page, network, backend, engine and model by joining the page's record with the server records of the same trace. The benchmarks in `bench/` measure chosen waits and sizes on demand and record them like any other measurement; one of them instead drives a browser through the app and checks that the page's own records arrive. `reports/` holds written reports of evaluation rounds on the app and the factory, and `README.md` explains how to use all of it and how to add a measurement.

Apart from these records, what the factory did and what its reviews read and said is kept for good: figures on waves, tasks, agents, reviews, gates and messages, review findings, the reviewers' prompts, patches and reports, and, from the app's database, what became of workspace review rounds and their translations. So is every tool call of every Pi session on the machine, the user's included. `factory_export.py`, which the backend runs at start and hourly outside a preview, asks the factory and the database for them and has `tool_calls.py` read the changed session files; `factory_records.py` stores and reads the tables, those that may hold prompts, code or answers in a folder apart, and `review_records.py` declares the review tables. A part of the export that fails leaves its stored records whole and the other parts their turn, and after a failed or broken-off factory part the next export asks for everything again.

Because the calls are stored, `session_cleanup.py` can remove old tool output from Pi's session files for good: from factory agents' sessions that a factory analysis report has judged, and from any session idle for a month. It only counts without `--delete`.

## Boundaries

- The reader, compaction and the factory, review and tool call records must not be imported by a serving process: their table library, polars, would cost memory and start time
- The Python recorder uses the standard library only; the app imports it through `lib.foundation.perf`

## Where to change

- Add a field to a record: `perf/record-cases.json`, `perf/recorder.py`, `perf/recorder.ts`, `perf/store.py`
- Change how long records are kept: `perf/compact.py`
- Change how a user's wait is split among page, network, backend, engine and model: `perf/browser_report.py`
- Keep another figure or review text of the factory for good: `perf/factory_export.py`, `perf/factory_records.py`, `perf/review_records.py`
- Change what is stored of a tool call, or which session output is removed: `perf/session_cleanup.py`, `perf/session_links.py`, `perf/tool_calls.py`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`bench/`](perf/bench.md)                          | Commands that measure one user-visible wait or size each on demand, to compare commits and instances. |
| [`reports/`](perf/reports.md)                      | Dated written reports of evaluation rounds on the performance of the app and on the agent factory. |
| [`README.md`](perf/README.md.md)                   | Explains the performance records and factory records: what is kept, where it lies, how to read, report and measure. |
| [`browser_report.py`](perf/browser_report.py.md)   | Reports what users felt in the web page: waits split by cause, traffic, smoothness, slow inputs and memory. |
| [`compact.py`](perf/compact.py.md)                 | Turns finished days of raw performance records into Parquet with daily summaries and drops old detail. |
| [`factory_export.py`](perf/factory_export.py.md)   | Command that copies the agent factory's figures and reviews and the app's workspace reviews into lasting records. |
| [`factory_records.py`](perf/factory_records.py.md) | Stores records of the agent factory for good in Parquet tables, and reads them back as polars frames. |
| [`follow.py`](perf/follow.py.md)                   | Command that follows one performance figure over days or weeks and names the commits where it jumped. |
| [`moment_report.py`](perf/moment_report.py.md)     | Reports what the machine, its processes and agents were doing at a given time or during the slowest events. |
| [`package.json`](perf/package.json.md)             | Makes the TypeScript performance recorder importable as the workspace package `perf`, with its type check. |
| [`record-cases.json`](perf/record-cases.json.md)   | Shared test cases that hold the Python and TypeScript performance recorders to the same record line format. |
| [`recorder.py`](perf/recorder.py.md)               | Records timings and sizes measured in the app's Python processes as one JSON line per event. |
| [`recorder.ts`](perf/recorder.ts.md)               | Records timings, traces and event loop lag of the app's TypeScript processes as one JSON line per event. |
| [`report.py`](perf/report.py.md)                   | Command that reports where the app's time goes, ranking bottlenecks from the performance records. |
| [`report_parts.py`](perf/report_parts.py.md)       | Shared rules of the performance reports: which records count, what they are compared with and how they print. |
| [`review_records.py`](perf/review_records.py.md)   | Declares the lasting tables of code reviews and their translations, and tells what became of each finding. |
| [`session_cleanup.py`](perf/session_cleanup.py.md) | `python -m perf.session_cleanup [--delete]` removes old tool output from Pi's session files; without the flag it only… |
| [`session_links.py`](perf/session_links.py.md)     | Tells what a session of the factory's agents belonged to: supervisor, wave, plan, workspace and the factory's commit. |
| [`store.py`](perf/store.py.md)                     | Reads the stored performance records and daily summaries as polars frames, raw and compacted alike. |
| [`tool_calls.py`](perf/tool_calls.py.md)           | Records every tool call of every Pi session for good, so the sessions may lose their tool output later. |
| [`tsconfig.json`](perf/tsconfig.json.md)           | TypeScript type-check settings for the TypeScript files directly in `perf/`. |

## Entry points

- [`perf/compact.py`](perf/compact.py.md) — `python -m perf.compact`, run by the backend or by hand
- [`perf/factory_export.py`](perf/factory_export.py.md) — `python -m perf.factory_export [--all]`
- [`perf/follow.py`](perf/follow.py.md) — `uv run python -m perf.follow --area A --name N`
- [`perf/report.py`](perf/report.py.md) — `uv run python -m perf.report`: the performance reports

## Imports from

- [`src/`](src.md)
- [`src/backend/`](src/backend.md)
- [`src/lib/factory_client/`](src/lib/factory_client.md)
- [`src/lib/foundation/`](src/lib/foundation.md)
- [`src/lib/storage/`](src/lib/storage.md)
- [`src/lib/threads/`](src/lib/threads.md)

## Imported by

- [`skills/analyze-factory/`](skills/analyze-factory.md)
- [`src/lib/foundation/`](src/lib/foundation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`record`](perf/recorder.py.md#interface-record) | function | ×4 | ×5 | Record one event that ended *at*, by default now. | `perf/recorder.py:275-306` |
| [`is_recording`](perf/recorder.py.md#interface-is_recording) | function | ×3 | ×2 |  | `perf/recorder.py:271-272` |
| [`Action`](perf/recorder.py.md#interface-Action) | class | ×2 | ×1 | One user action, such as a request: its trace and the time it waited for models. | `perf/recorder.py:86-106` |
| [`Outcome`](perf/recorder.py.md#interface-Outcome) | constant | ×2 | ×2 |  | `perf/recorder.py:27` |
| [`action`](perf/recorder.py.md#interface-action) | function | ×2 | ×1 | Make *trace* the current one for the block, a new one when it is None or invalid. | `perf/recorder.py:343-352` |
| [`data_dir`](perf/recorder.py.md#interface-data_dir) | function | ×2 | ×2 | The folder all instances of this machine record into. | `perf/recorder.py:235-239` |
| [`start_recording`](perf/recorder.py.md#interface-start_recording) | function | ×2 | ×1 | Record from now on, as *instance* or else the one the environment names; without either recording stays off. | `perf/recorder.py:242-258` |
| [`stop_recording`](perf/recorder.py.md#interface-stop_recording) | function | ×2 | ×1 | Write what is buffered and stop. | `perf/recorder.py:261-268` |
| [`tally`](perf/recorder.py.md#interface-tally) | function | ×2 | ×1 | Count a frequent event: one record per minute, area and name holds the sums. | `perf/recorder.py:309-313` |
| [`AGENTS`](perf/factory_records.py.md#interface-AGENTS) | constant | ×1 | ×1 |  | `perf/factory_records.py:230-254` |
| [`Detail`](perf/recorder.py.md#interface-Detail) | constant | ×1 | ×0 |  | `perf/recorder.py:28` |
| [`DetailValue`](perf/recorder.py.md#interface-DetailValue) | unknown | ×1 | ×0 |  | `perf/recorder.py` |
| [`GATES`](perf/factory_records.py.md#interface-GATES) | constant | ×1 | ×1 |  | `perf/factory_records.py:286-309` |
| [`Instance`](perf/recorder.py.md#interface-Instance) | constant | ×1 | ×0 |  | `perf/recorder.py:26` |
| [`MESSAGES`](perf/factory_records.py.md#interface-MESSAGES) | constant | ×1 | ×1 |  | `perf/factory_records.py:310-332` |
| [`PerfRecord`](perf/recorder.py.md#interface-PerfRecord) | class | ×1 | ×0 | One line of a raw file. `ms` and `bytes` are sums when `count` is given; `ms` leaves out awaited model time. | `perf/recorder.py:43-56` |
| [`REVIEWS`](perf/factory_records.py.md#interface-REVIEWS) | constant | ×1 | ×2 |  | `perf/factory_records.py:255-285` |
| [`TASKS`](perf/factory_records.py.md#interface-TASKS) | constant | ×1 | ×2 |  | `perf/factory_records.py:206-229` |
| [`TOOL_CALLS`](perf/tool_calls.py.md#interface-TOOL_CALLS) | constant | ×1 | ×1 |  | `perf/tool_calls.py:49-87` |
| [`TOOL_CALL_TEXTS`](perf/tool_calls.py.md#interface-TOOL_CALL_TEXTS) | constant | ×1 | ×1 |  | `perf/tool_calls.py:88-94` |
| [`WAVES`](perf/factory_records.py.md#interface-WAVES) | constant | ×1 | ×1 |  | `perf/factory_records.py:173-205` |
| [`WORKSPACE_REVIEWS`](perf/review_records.py.md#interface-WORKSPACE_REVIEWS) | constant | ×1 | ×1 |  | `perf/review_records.py:14-24` |
| [`current_trace`](perf/recorder.py.md#interface-current_trace) | function | ×1 | ×0 | The trace of the enclosing action, also in a thread `asyncio.to_thread` started. | `perf/recorder.py:355-358` |
| [`finding_outcomes`](perf/review_records.py.md#interface-finding_outcomes) | function | ×1 | ×1 | Tell for each row of `REVIEW_FINDINGS` what was last said of it; what nobody said is null. | `perf/review_records.py:109-146` |
| [`measure`](perf/recorder.py.md#interface-measure) | function | ×1 | ×0 | Record how long the block takes; what it puts into the yielded dict joins *detail*. | `perf/recorder.py:317-331` |
| [`model_wait`](perf/recorder.py.md#interface-model_wait) | function | ×1 | ×0 | `measure` a wait for a model and count it as model time of the enclosing action; *area* starts with `model.`. | `perf/recorder.py:335-339` |
| [`read_entries`](perf/tool_calls.py.md#interface-read_entries) | function | ×1 | ×1 | Return the entries of a session file, None for another file. | `perf/tool_calls.py:217-229` |
| [`scan`](perf/factory_records.py.md#interface-scan) | function | ×1 | ×11 | Read all rows ever stored, one per key; a column or struct field never stored is null. | `perf/factory_records.py:335-347` |
| [`session_files`](perf/tool_calls.py.md#interface-session_files) | function | ×1 | ×1 | Return the files that may be sessions of Pi, the one unchanged for longest first. | `perf/tool_calls.py:201-214` |

**`record`** · `perf/recorder.py:275-306` · function · ×4 files · ×5 uses

```python
def record(
    area: str,
    name: str,
    *,
    ms: float | None = None,
    bytes: int | None = None,
    count: int = 1,
    outcome: Outcome = "ok",
    trace: str | None = None,
    at: datetime | None = None,
    detail: Mapping[str, DetailValue] | None = None,
    is_agent: bool = False,
) -> None
```

Record one event that ended *at*, by default now.

Parameters
----------
trace : str | None
    str -> this trace, left out when it is not a valid one
    None -> the current trace
is_agent : bool
    An agent's browser caused the event: its instance is `agent` in place of `dev` or `production`.

**`is_recording`** · `perf/recorder.py:271-272` · function · ×3 files · ×2 uses

```python
def is_recording() -> bool
```

**`Action`** · `perf/recorder.py:86-106` · class · ×2 files · ×1 uses

```python
class Action
```

One user action, such as a request: its trace and the time it waited for models.

**`Outcome`** · `perf/recorder.py:27` · constant · ×2 files · ×2 uses

```python
Outcome
```

**`action`** · `perf/recorder.py:343-352` · function · ×2 files · ×1 uses

```python
def action(trace: str | None) -> Iterator[Action]
```

Make *trace* the current one for the block, a new one when it is None or invalid.

**`data_dir`** · `perf/recorder.py:235-239` · function · ×2 files · ×2 uses

```python
def data_dir() -> Path
```

The folder all instances of this machine record into.

**`start_recording`** · `perf/recorder.py:242-258` · function · ×2 files · ×1 uses

```python
def start_recording(process: str, instance: Instance | None = None, checkout: Path | None = None) -> None
```

Record from now on, as *instance* or else the one the environment names; without either recording stays off.

The variable leaves the environment, so that no child process records as this instance. The records carry the commit
of *checkout*, by default the one this code lies in.

**`stop_recording`** · `perf/recorder.py:261-268` · function · ×2 files · ×1 uses

```python
def stop_recording() -> None
```

Write what is buffered and stop.

**`tally`** · `perf/recorder.py:309-313` · function · ×2 files · ×1 uses

```python
def tally(area: str, name: str, bytes: int) -> None
```

Count a frequent event: one record per minute, area and name holds the sums.

**`AGENTS`** · `perf/factory_records.py:230-254` · constant · ×1 files · ×1 uses

```python
AGENTS
```

**`Detail`** · `perf/recorder.py:28` · constant · ×1 files · ×0 uses

```python
Detail
```

**`DetailValue`** · `perf/recorder.py` · unknown · ×1 files · ×0 uses

**`GATES`** · `perf/factory_records.py:286-309` · constant · ×1 files · ×1 uses

```python
GATES
```

**`Instance`** · `perf/recorder.py:26` · constant · ×1 files · ×0 uses

```python
Instance
```

**`MESSAGES`** · `perf/factory_records.py:310-332` · constant · ×1 files · ×1 uses

```python
MESSAGES
```

**`PerfRecord`** · `perf/recorder.py:43-56` · class · ×1 files · ×0 uses

```python
class PerfRecord(TypedDict)
```

One line of a raw file. `ms` and `bytes` are sums when `count` is given; `ms` leaves out awaited model time.

**`REVIEWS`** · `perf/factory_records.py:255-285` · constant · ×1 files · ×2 uses

```python
REVIEWS
```

**`TASKS`** · `perf/factory_records.py:206-229` · constant · ×1 files · ×2 uses

```python
TASKS
```

**`TOOL_CALLS`** · `perf/tool_calls.py:49-87` · constant · ×1 files · ×1 uses

```python
TOOL_CALLS
```

**`TOOL_CALL_TEXTS`** · `perf/tool_calls.py:88-94` · constant · ×1 files · ×1 uses

```python
TOOL_CALL_TEXTS
```

**`WAVES`** · `perf/factory_records.py:173-205` · constant · ×1 files · ×1 uses

```python
WAVES
```

**`WORKSPACE_REVIEWS`** · `perf/review_records.py:14-24` · constant · ×1 files · ×1 uses

```python
WORKSPACE_REVIEWS
```

**`current_trace`** · `perf/recorder.py:355-358` · function · ×1 files · ×0 uses

```python
def current_trace() -> str | None
```

The trace of the enclosing action, also in a thread `asyncio.to_thread` started.

**`finding_outcomes`** · `perf/review_records.py:109-146` · function · ×1 files · ×1 uses

```python
def finding_outcomes() -> pl.LazyFrame
```

Tell for each row of `REVIEW_FINDINGS` what was last said of it; what nobody said is null.

- `workspace`: null for a finding of a wave's review
- `answer`, `answerReason`: of who had to fix it
- `isSettled`: whether the last reviewer asked about it closed it
- `mustFix`: the ruling of the wave's orchestrator or of the workspace's user
- `pointState`: of a medium finding on its plan's list of points

**`measure`** · `perf/recorder.py:317-331` · function · ×1 files · ×0 uses

```python
def measure(area: str, name: str, *, detail: Detail | None = None) -> Iterator[dict[str, str | int | float | bool]]
```

Record how long the block takes; what it puts into the yielded dict joins *detail*.

**`model_wait`** · `perf/recorder.py:335-339` · function · ×1 files · ×0 uses

```python
def model_wait(area: str, name: str) -> Iterator[None]
```

`measure` a wait for a model and count it as model time of the enclosing action; *area* starts with `model.`.

**`read_entries`** · `perf/tool_calls.py:217-229` · function · ×1 files · ×1 uses

```python
def read_entries(path: Path) -> list[Entry] | None
```

Return the entries of a session file, None for another file.

Raises UnreadableSession for a session with a line that is no JSON.

**`scan`** · `perf/factory_records.py:335-347` · function · ×1 files · ×11 uses

```python
def scan(table: Table) -> pl.LazyFrame
```

Read all rows ever stored, one per key; a column or struct field never stored is null.

The rows are those stored now; of a table split by day, those stored when the query runs.

**`session_files`** · `perf/tool_calls.py:201-214` · function · ×1 files · ×1 uses

```python
def session_files() -> list[Path]
```

Return the files that may be sessions of Pi, the one unchanged for longest first.

Raises NoSessionsFolder rather than passing for a user without sessions.
