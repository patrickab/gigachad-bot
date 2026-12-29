# `perf/recorder.ts`

Records timings, traces and event loop lag of the app's TypeScript processes as one JSON line per event.

It is the TypeScript counterpart of `perf/recorder.py`, imported as the package `perf` by genai-host and the Pi service. Both write the same files and line format.

Consumes:
- `GIGACHAD_PERF_INSTANCE` (unset and no instance given: nothing is recorded) and `GIGACHAD_PERF_DIR`
- The commit of the checkout it lies in, `unknown` in a release without `.git`

Provides:
- Events, timed calls, periodic samples and event loop stalls in `raw/<UTC day>/<process>-<pid>-<random>.jsonl`
- A trace that follows everything awaited within a call

Invariants:
- Recording neither throws nor blocks: what does not fit or cannot be written is dropped and counted
- `area`, `name` and `detail` hold no user text, paths, queries or secrets
- The line format matches the Python recorder (`perf/record-cases.json`)

State:
- One recorder per process with up to 10,000 buffered lines

Facts:
- `Bun.spawn` without `env` still hands a child the removed instance variable: pass `env: process.env`
- A signal the process does not handle loses the last second of records
- A stall's time is the gap between two ticks, up to 50 ms more than the stall itself

## Directory

- [`perf/`](../perf.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Detail`](#interface-Detail) | type | ×0 | ×0 |  | `perf/recorder.ts:19` |
| [`Instance`](#interface-Instance) | type | ×0 | ×0 |  | `perf/recorder.ts:16` |
| [`Outcome`](#interface-Outcome) | type | ×0 | ×0 |  | `perf/recorder.ts:17` |
| [`PerfRecord`](#interface-PerfRecord) | interface | ×0 | ×0 | One line of a raw file. `area`, `name` and `detail` never hold user text, paths, queries or secrets. A `sample.*`… | `perf/recorder.ts:25-41` |
| [`currentTrace`](#interface-currentTrace) | function | ×0 | ×0 |  | `perf/recorder.ts:228-230` |
| [`measure`](#interface-measure) | function | ×0 | ×0 | Records how long `run` takes; a rejection is recorded as `error` and passed on. | `perf/recorder.ts:207-217` |
| [`record`](#interface-record) | function | ×0 | ×0 | Records an event that ended now, or at `at`; without a valid `trace` it gets the current one. | `perf/recorder.ts:176-204` |
| [`recordSamples`](#interface-recordSamples) | function | ×0 | ×0 | Records what `read` answers about every `SAMPLE_INTERVAL_MS`, as a sample. Does nothing before `startRecording`. | `perf/recorder.ts:233-241` |
| [`runWithTrace`](#interface-runWithTrace) | function | ×0 | ×0 | Runs `run` and all it awaits under `trace`; under none when it is undefined or invalid. | `perf/recorder.ts:224-226` |
| [`startRecording`](#interface-startRecording) | function | ×0 | ×0 | Turns recording on for this process, once, as `instance` or else the one the environment names; without either it stays… | `perf/recorder.ts:163-173` |
| [`watchEventLoop`](#interface-watchEventLoop) | function | ×0 | ×0 | Records every stall of the event loop from `LOOP_STALL_MS` on, and a sample of the lag of its ticks about every… | `perf/recorder.ts:249-273` |

<a id="interface-Detail"></a>

**`Detail`** · `perf/recorder.ts:19` · type · ×0 files · ×0 uses

```ts
export type Detail
```

<a id="interface-Instance"></a>

**`Instance`** · `perf/recorder.ts:16` · type · ×0 files · ×0 uses

```ts
export type Instance
```

<a id="interface-Outcome"></a>

**`Outcome`** · `perf/recorder.ts:17` · type · ×0 files · ×0 uses

```ts
export type Outcome
```

<a id="interface-PerfRecord"></a>

**`PerfRecord`** · `perf/recorder.ts:25-41` · interface · ×0 files · ×0 uses

```ts
export interface PerfRecord
```

One line of a raw file. `area`, `name` and `detail` never hold user text, paths, queries or secrets.
A `sample.*` record is a state, not an event: it tells of the `detail.interval_ms` that end at its `at`.

<a id="interface-currentTrace"></a>

**`currentTrace`** · `perf/recorder.ts:228-230` · function · ×0 files · ×0 uses

```ts
export function currentTrace(): string | undefined
```

<a id="interface-measure"></a>

**`measure`** · `perf/recorder.ts:207-217` · function · ×0 files · ×0 uses

```ts
export async function measure<Result>(area: string, name: string, run: () => Promise<Result>, detail?: Detail): Promise<Result>
```

Records how long `run` takes; a rejection is recorded as `error` and passed on.

<a id="interface-record"></a>

**`record`** · `perf/recorder.ts:176-204` · function · ×0 files · ×0 uses

```ts
export function record(event: {
  area: string;
  name: string;
  ms?: number;
  bytes?: number;
  count?: number;
  outcome?: Outcome;
  trace?: string;
  at?: Date;
  detail?: Detail;
}): void
```

Records an event that ended now, or at `at`; without a valid `trace` it gets the current one.

<a id="interface-recordSamples"></a>

**`recordSamples`** · `perf/recorder.ts:233-241` · function · ×0 files · ×0 uses

```ts
export function recordSamples(area: string, name: string, read: () => Detail): void
```

Records what `read` answers about every `SAMPLE_INTERVAL_MS`, as a sample. Does nothing before `startRecording`.

<a id="interface-runWithTrace"></a>

**`runWithTrace`** · `perf/recorder.ts:224-226` · function · ×0 files · ×0 uses

```ts
export function runWithTrace<Result>(trace: string | undefined, run: () => Result): Result
```

Runs `run` and all it awaits under `trace`; under none when it is undefined or invalid.

<a id="interface-startRecording"></a>

**`startRecording`** · `perf/recorder.ts:163-173` · function · ×0 files · ×0 uses

```ts
export function startRecording(processName: string, instance?: Instance): void
```

Turns recording on for this process, once, as `instance` or else the one the environment names; without either it stays
off. The variable leaves the environment, so that no child inherits it.

<a id="interface-watchEventLoop"></a>

**`watchEventLoop`** · `perf/recorder.ts:249-273` · function · ×0 files · ×0 uses

```ts
export function watchEventLoop(processName: string, sampleIntervalMs = SAMPLE_INTERVAL_MS): void
```

Records every stall of the event loop from `LOOP_STALL_MS` on, and a sample of the lag of its ticks about every
`sampleIntervalMs`. Does nothing before `startRecording`.

A stall's `ms` is the time between two ticks, up to `LOOP_TICK_MS` more than the stall itself.
