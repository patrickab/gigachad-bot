# `src/frontend/lib/perf/smoothness.ts`

Records how smoothly the page runs: long frames, dropped frames, slow inputs and memory.

The browser's share of the performance records: what the user feels beyond single interactions. A bounded number of records is kept per minute; long frames the page slept through and what the browser cannot measure are left out.

Consumes:
- Browser performance observers and animation frames, and the buffer of page records

Provides:
- Records of the areas long frame, frames, slow input and memory

Invariants:
- Recording starts before sending does, so a page that gets hidden hands over its minute before it sends
- Strings in a record's detail must match the backend's pattern, which refuses the whole batch otherwise

State:
- The open minute's frame intervals and records, in module memory

Facts:
- A long frame with 250 ms or more of unblocked time counts as slept through and is dropped; `blockingDuration` alone would not tell it from a stutter, since slept frames block for some ms and many short stutters for none
- The display rate is read from the frames themselves (the low tenth of the intervals), so a minute in which nearly every second frame is dropped throughout passes for a display of half the rate

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)
- [`src/frontend/lib/perf/recording.ts`](recording.ts.md)
- [`src/frontend/lib/perf/records.ts`](records.ts.md)
- [`src/frontend/lib/perf/requestTimings.ts`](requestTimings.ts.md)
- [`src/frontend/lib/perf/sending.ts`](sending.ts.md)
- [`src/frontend/lib/perf/view.ts`](view.ts.md)

## Imported by

- [`src/frontend/lib/perf/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`followFrames`](#interface-followFrames) | function | ×1 | ×1 | Count frames until nothing streams or scrolls any more; call it when one of them begins. | `src/frontend/lib/perf/smoothness.ts:170-175` |
| [`startSmoothnessRecording`](#interface-startSmoothnessRecording) | function | ×1 | ×1 | Observe from now on; call it before `startSending`, so that a page that gets hidden hands over its minute before it… | `src/frontend/lib/perf/smoothness.ts:64-73` |

<a id="interface-followFrames"></a>

**`followFrames`** · `src/frontend/lib/perf/smoothness.ts:170-175` · function · ×1 files · ×1 uses

```ts
export function followFrames(): void
```

Count frames until nothing streams or scrolls any more; call it when one of them begins.

<a id="interface-startSmoothnessRecording"></a>

**`startSmoothnessRecording`** · `src/frontend/lib/perf/smoothness.ts:64-73` · function · ×1 files · ×1 uses

```ts
export function startSmoothnessRecording(): void
```

Observe from now on; call it before `startSending`, so that a page that gets hidden hands over its minute before it sends.
