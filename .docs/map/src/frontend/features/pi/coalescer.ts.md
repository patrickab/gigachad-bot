# `src/frontend/features/pi/coalescer.ts`

Ported from omp-web `lib/message-update-coalescer.ts` (https://github.com/ompweb-dev/ompweb, MIT, Copyright (c) 2026…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)

## Imported by

- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createTranscriptCoalescer`](#interface-createTranscriptCoalescer) | function | ×1 | ×1 | Batches streaming records into one `events` action per animation frame, so a burst of deltas renders once. | `src/frontend/features/pi/coalescer.ts:58-89` |
| [`scheduleAtDisplayRate`](#interface-scheduleAtDisplayRate) | function | ×1 | ×1 | Next animation frame, the one after when `flush` last ran under `MIN_FLUSH_MS` ago; a hidden tab stalls… | `src/frontend/features/pi/coalescer.ts:18-33` |
| [`scheduleWhileUnseen`](#interface-scheduleWhileUnseen) | function | ×1 | ×1 | A trailing `UNSEEN_FLUSH_MS` timer, for a transcript no view shows. | `src/frontend/features/pi/coalescer.ts:39-42` |
| [`FlushScheduler`](#interface-FlushScheduler) | type | ×0 | ×0 | Schedules `flush` and returns a cancel function. | `src/frontend/features/pi/coalescer.ts:8` |
| [`TranscriptCoalescer`](#interface-TranscriptCoalescer) | interface | ×0 | ×0 |  | `src/frontend/features/pi/coalescer.ts:44-51` |

<a id="interface-createTranscriptCoalescer"></a>

**`createTranscriptCoalescer`** · `src/frontend/features/pi/coalescer.ts:58-89` · function · ×1 files · ×1 uses

```ts
export function createTranscriptCoalescer(dispatch: (action: TranscriptAction) => void, schedule: FlushScheduler = scheduleAtDisplayRate): TranscriptCoalescer
```

Batches streaming records into one `events` action per animation frame, so a burst of deltas renders once.

Every other action (`message_end`, snapshot, resync, ...) flushes the buffer before it is dispatched, so actions apply in arrival order.

<a id="interface-scheduleAtDisplayRate"></a>

**`scheduleAtDisplayRate`** · `src/frontend/features/pi/coalescer.ts:18-33` · function · ×1 files · ×1 uses

```ts
export function scheduleAtDisplayRate(flush: () => void): () => void
```

Next animation frame, the one after when `flush` last ran under `MIN_FLUSH_MS` ago;
a hidden tab stalls `requestAnimationFrame`, so it (and a non-browser) gets a trailing 50 ms timer.

<a id="interface-scheduleWhileUnseen"></a>

**`scheduleWhileUnseen`** · `src/frontend/features/pi/coalescer.ts:39-42` · function · ×1 files · ×1 uses

```ts
export function scheduleWhileUnseen(flush: () => void): () => void
```

A trailing `UNSEEN_FLUSH_MS` timer, for a transcript no view shows.

<a id="interface-FlushScheduler"></a>

**`FlushScheduler`** · `src/frontend/features/pi/coalescer.ts:8` · type · ×0 files · ×0 uses

```ts
export type FlushScheduler
```

Schedules `flush` and returns a cancel function.

<a id="interface-TranscriptCoalescer"></a>

**`TranscriptCoalescer`** · `src/frontend/features/pi/coalescer.ts:44-51` · interface · ×0 files · ×0 uses

```ts
export interface TranscriptCoalescer
```
