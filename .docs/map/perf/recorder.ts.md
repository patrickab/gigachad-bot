# `perf/recorder.ts`

Records what the app's TypeScript processes spend their time on, as JSON lines the perf reports read.

## Directory

- [`perf/`](../perf.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Detail`](#interface-Detail) | type | ×0 | ×0 |  | `perf/recorder.ts:27` |
| [`Instance`](#interface-Instance) | type | ×0 | ×0 |  | `perf/recorder.ts:24` |
| [`Outcome`](#interface-Outcome) | type | ×0 | ×0 |  | `perf/recorder.ts:25` |
| [`PerfRecord`](#interface-PerfRecord) | interface | ×0 | ×0 | One line of a raw file. | `perf/recorder.ts:30-46` |
| [`currentTrace`](#interface-currentTrace) | function | ×0 | ×0 |  | `perf/recorder.ts:237-239` |
| [`measure`](#interface-measure) | function | ×0 | ×0 | Records how long `run` takes; a rejection is recorded as `error` and passed on. | `perf/recorder.ts:216-226` |
| [`record`](#interface-record) | function | ×0 | ×0 | Records an event that ended now, or at `at`; without a valid `trace` it gets the current one. | `perf/recorder.ts:185-213` |
| [`recordSamples`](#interface-recordSamples) | function | ×0 | ×0 | Records what `read` answers about every `SAMPLE_INTERVAL_MS`, as a sample. Call it after `startRecording`. | `perf/recorder.ts:242-250` |
| [`runWithTrace`](#interface-runWithTrace) | function | ×0 | ×0 | Runs `run` and all it awaits under `trace`; under none when it is undefined or invalid. | `perf/recorder.ts:233-235` |
| [`startRecording`](#interface-startRecording) | function | ×0 | ×0 | Turns recording on for this process, once: a later call changes nothing. | `perf/recorder.ts:173-182` |
| [`watchEventLoop`](#interface-watchEventLoop) | function | ×0 | ×0 | Records every stall of the event loop from `LOOP_STALL_MS` on, and a sample of the lag of its ticks about every… | `perf/recorder.ts:259-283` |

<a id="interface-Detail"></a>

**`Detail`** · `perf/recorder.ts:27` · type · ×0 files · ×0 uses

```ts
export type Detail
```

<a id="interface-Instance"></a>

**`Instance`** · `perf/recorder.ts:24` · type · ×0 files · ×0 uses

```ts
export type Instance
```

<a id="interface-Outcome"></a>

**`Outcome`** · `perf/recorder.ts:25` · type · ×0 files · ×0 uses

```ts
export type Outcome
```

<a id="interface-PerfRecord"></a>

**`PerfRecord`** · `perf/recorder.ts:30-46` · interface · ×0 files · ×0 uses

```ts
export interface PerfRecord
```

One line of a raw file.

<a id="interface-currentTrace"></a>

**`currentTrace`** · `perf/recorder.ts:237-239` · function · ×0 files · ×0 uses

```ts
export function currentTrace(): string | undefined
```

<a id="interface-measure"></a>

**`measure`** · `perf/recorder.ts:216-226` · function · ×0 files · ×0 uses

```ts
export async function measure<Result>(area: string, name: string, run: () => Promise<Result>, detail?: Detail): Promise<Result>
```

Records how long `run` takes; a rejection is recorded as `error` and passed on.

<a id="interface-record"></a>

**`record`** · `perf/recorder.ts:185-213` · function · ×0 files · ×0 uses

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

**`recordSamples`** · `perf/recorder.ts:242-250` · function · ×0 files · ×0 uses

```ts
export function recordSamples(area: string, name: string, read: () => Detail): void
```

Records what `read` answers about every `SAMPLE_INTERVAL_MS`, as a sample. Call it after `startRecording`.

<a id="interface-runWithTrace"></a>

**`runWithTrace`** · `perf/recorder.ts:233-235` · function · ×0 files · ×0 uses

```ts
export function runWithTrace<Result>(trace: string | undefined, run: () => Result): Result
```

Runs `run` and all it awaits under `trace`; under none when it is undefined or invalid.

<a id="interface-startRecording"></a>

**`startRecording`** · `perf/recorder.ts:173-182` · function · ×0 files · ×0 uses

```ts
export function startRecording(processName: string, instance?: Instance): void
```

Turns recording on for this process, once: a later call changes nothing.

Without `instance` the environment names it, and the variable is removed there so that no child inherits it. Without
either, recording stays off.

<a id="interface-watchEventLoop"></a>

**`watchEventLoop`** · `perf/recorder.ts:259-283` · function · ×0 files · ×0 uses

```ts
export function watchEventLoop(processName: string, sampleIntervalMs = SAMPLE_INTERVAL_MS): void
```

Records every stall of the event loop from `LOOP_STALL_MS` on, and a sample of the lag of its ticks about every
`sampleIntervalMs`. Call it after `startRecording`.

A stall's `ms` is the time between two ticks: up to one tick more than the stall, so that none of this length is missed.
A tick's lag is how much later than `LOOP_TICK_MS` it came.
