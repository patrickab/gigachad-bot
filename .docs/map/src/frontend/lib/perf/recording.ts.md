# `src/frontend/lib/perf/recording.ts`

The switch saying whether this page load records performance; off until turned on.

Provides:
- Turning recording on and asking whether it is on

State:
- One module flag per page load, with no way to turn it off

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imported by

- [`src/frontend/lib/perf/index.ts`](index.ts.md)
- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/records.ts`](records.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](requestHeaders.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](smoothness.ts.md)
- [`src/frontend/lib/perf/streamMessages.ts`](streamMessages.ts.md)
- [`src/frontend/lib/perf/view.ts`](view.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isRecording`](#interface-isRecording) | function | ×7 | ×8 |  | `src/frontend/lib/perf/recording.ts:8-10` |
| [`turnRecordingOn`](#interface-turnRecordingOn) | function | ×1 | ×1 |  | `src/frontend/lib/perf/recording.ts:4-6` |

<a id="interface-isRecording"></a>

**`isRecording`** · `src/frontend/lib/perf/recording.ts:8-10` · function · ×7 files · ×8 uses

```ts
export function isRecording(): boolean
```

<a id="interface-turnRecordingOn"></a>

**`turnRecordingOn`** · `src/frontend/lib/perf/recording.ts:4-6` · function · ×1 files · ×1 uses

```ts
export function turnRecordingOn(): void
```
