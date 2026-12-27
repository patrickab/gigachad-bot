# `src/frontend/lib/perf/requestTimings.ts`

Which requests ran under an interaction's trace, and how long: from the browser's resource timing.

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imported by

- [`src/frontend/lib/perf/index.ts`](index.ts.md)
- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/requestHeaders.ts`](requestHeaders.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](smoothness.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`newTrace`](#interface-newTrace) | function | ×2 | ×2 | A new trace id, 16 hex digits as the backend's own. | `src/frontend/lib/perf/requestTimings.ts:16-19` |
| [`roundMs`](#interface-roundMs) | function | ×2 | ×8 | Milliseconds without the digits the browser's clock does not resolve. | `src/frontend/lib/perf/requestTimings.ts:22-24` |
| [`noteRequest`](#interface-noteRequest) | function | ×1 | ×1 | Note that a request starting now carries `trace`. | `src/frontend/lib/perf/requestTimings.ts:45-47` |
| [`observeRequests`](#interface-observeRequests) | function | ×1 | ×1 | Follow the browser's timing of requests; those below `getApiBase()` count. It is asked late: the desktop app chooses… | `src/frontend/lib/perf/requestTimings.ts:38-42` |
| [`requestsBefore`](#interface-requestsBefore) | function | ×1 | ×1 | The requests under `trace` begun before `paintedAt`, and the time at least one of them was under way until then. | `src/frontend/lib/perf/requestTimings.ts:64-75` |

<a id="interface-newTrace"></a>

**`newTrace`** · `src/frontend/lib/perf/requestTimings.ts:16-19` · function · ×2 files · ×2 uses

```ts
export function newTrace(): string
```

A new trace id, 16 hex digits as the backend's own.

<a id="interface-roundMs"></a>

**`roundMs`** · `src/frontend/lib/perf/requestTimings.ts:22-24` · function · ×2 files · ×8 uses

```ts
export function roundMs(ms: number): number
```

Milliseconds without the digits the browser's clock does not resolve.

<a id="interface-noteRequest"></a>

**`noteRequest`** · `src/frontend/lib/perf/requestTimings.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function noteRequest(trace: string): void
```

Note that a request starting now carries `trace`.

<a id="interface-observeRequests"></a>

**`observeRequests`** · `src/frontend/lib/perf/requestTimings.ts:38-42` · function · ×1 files · ×1 uses

```ts
export function observeRequests(getApiBase: () => string): void
```

Follow the browser's timing of requests; those below `getApiBase()` count. It is asked late: the desktop app chooses its server.

<a id="interface-requestsBefore"></a>

**`requestsBefore`** · `src/frontend/lib/perf/requestTimings.ts:64-75` · function · ×1 files · ×1 uses

```ts
export function requestsBefore(paintedAt: number, trace: string): { requests: number; request_ms?: number }
```

The requests under `trace` begun before `paintedAt`, and the time at least one of them was under way until then.

- `request_ms` is missing while the browser has not reported all of them: a part of them would pass for the whole
