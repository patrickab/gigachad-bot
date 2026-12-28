# `packages/harness-bridge/src/pi/service/liveProgress.ts`

Tells clients what a running Pi session is doing right now and shows the output of tools still running.

The transcript shows a tool's result only once the tool is done. This module fills the time before that: it reads Pi's events and publishes the session's current activity, such as thinking, writing, running tools, retrying or compacting, and the latest output of each running tool call. These values are live only and never become part of the stored event history; for performance analysis the module also records regularly which sessions have a Pi process and what each is doing.

Consumes:
- Pi's events of every live session, observed after the session itself took them
- The event log's live values, which replace each other and are not stored
- The `perf` package's periodic sample recorder, which records nothing unless the service started recording

Provides:
- One activity event per change, so streamed text gives one event instead of one per piece
- The end of a running call's text output, at most 8,000 characters and at most every 250 ms per call
- A `sample.agents` performance record about every 10 s naming each session whose Pi process is alive, with its activity kind or `idle`

Invariants:
- The end of a turn and the exit of the Pi process clear every value of the session
- Each partial output Pi sends replaces the one before; it is not appended

State:
- Per session, in memory: the current activity, the running calls and the output timers

Facts:
- A call's output stays until its result message, not its end: Pi sends the results of parallel calls only once all of them ended
- A nested call has no result message, so its output is cleared with its end
- An output that arrives within the interval is held back, and only the latest one goes out when the interval is over
- Compacting an idle session shows as an activity too, which ends with the compaction
- Only text parts of a partial result are shown; an empty output is ignored
- A sample's state is the one at the moment of the record, not over the interval before it

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/liveProgress.ts:38` |
| [`OUTPUT_TAIL_CHARS`](#interface-OUTPUT_TAIL_CHARS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/liveProgress.ts:12` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/liveProgress.ts:38` · unknown · ×1 files · ×1 uses

<a id="interface-OUTPUT_TAIL_CHARS"></a>

**`OUTPUT_TAIL_CHARS`** · `packages/harness-bridge/src/pi/service/liveProgress.ts:12` · constant · ×0 files · ×0 uses

```ts
export const OUTPUT_TAIL_CHARS
```
