# `src/frontend/lib/perf/smoothness.ts`

Records how smoothly the page runs: long frames, dropped frames, slow inputs and memory (contract browser-records).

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
| [`followFrames`](#interface-followFrames) | function | ×1 | ×1 | Count frames until nothing streams or scrolls any more; call it when one of them begins. | `src/frontend/lib/perf/smoothness.ts:171-175` |
| [`startSmoothnessRecording`](#interface-startSmoothnessRecording) | function | ×1 | ×1 | Observe from now on; call it before `startSending`, so that a page that gets hidden hands over its minute before it… | `src/frontend/lib/perf/smoothness.ts:67-76` |

<a id="interface-followFrames"></a>

**`followFrames`** · `src/frontend/lib/perf/smoothness.ts:171-175` · function · ×1 files · ×1 uses

```ts
export function followFrames(): void
```

Count frames until nothing streams or scrolls any more; call it when one of them begins.

<a id="interface-startSmoothnessRecording"></a>

**`startSmoothnessRecording`** · `src/frontend/lib/perf/smoothness.ts:67-76` · function · ×1 files · ×1 uses

```ts
export function startSmoothnessRecording(): void
```

Observe from now on; call it before `startSending`, so that a page that gets hidden hands over its minute before it sends.
