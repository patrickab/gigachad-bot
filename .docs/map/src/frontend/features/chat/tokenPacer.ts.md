# `src/frontend/features/chat/tokenPacer.ts`

Smooths streamed reply text, so it appears at a steady pace instead of in bursts.

Chunks from the model arrive unevenly. This buffer releases them a few characters per frame, trailing the stream by about 200 ms, at a speed that follows how fast text arrives. Text that is slow to draw is released less often in larger pieces, so the page stays responsive.

Consumes:
- Text chunks as they arrive, and a frame scheduler
- A receiver whose drawing is committed by a microtask queued during the emit, as React does: only that much is measured as drawing time

Provides:
- Text in order at a steady rate
- An immediate flush, for an abort or before an event that must follow the text
- A quick drain that resolves once everything is shown

Invariants:
- Text is never cut inside a surrogate pair
- A paced emit follows the previous emit after at least 12 ms and at least twice the time that one took to draw, also during the final drain; only flush ignores this

State:
- Queue, speed estimate, and time and drawing cost of the last emit per pacer

Facts:
- Browsers stop frames in hidden or unfocused windows, so a timer takes over after 100 ms
- The 12 ms minimum spares fast displays needless renders
- The time one emit may account for is capped at 100 ms, or at the drawing gap when that is longer: a fixed cap would let the text fall behind when drawing is slow
- Time comes from `performance.now()`, because the frame argument has another origin in some environments

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imported by

- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createTokenPacer`](#interface-createTokenPacer) | function | ×1 | ×1 |  | `src/frontend/features/chat/tokenPacer.ts:59-151` |
| [`TokenPacer`](#interface-TokenPacer) | interface | ×0 | ×0 |  | `src/frontend/features/chat/tokenPacer.ts:17-23` |

<a id="interface-createTokenPacer"></a>

**`createTokenPacer`** · `src/frontend/features/chat/tokenPacer.ts:59-151` · function · ×1 files · ×1 uses

```ts
export function createTokenPacer(emit: (text: string) => void, scheduler: Scheduler = browserScheduler): TokenPacer
```

<a id="interface-TokenPacer"></a>

**`TokenPacer`** · `src/frontend/features/chat/tokenPacer.ts:17-23` · interface · ×0 files · ×0 uses

```ts
export interface TokenPacer
```
