# `src/frontend/features/chat/tokenPacer.ts`

Smooths streamed reply text, so it appears at a steady pace instead of in bursts.

Chunks from the model arrive unevenly. This buffer releases them a few characters per frame, trailing the stream by about 200 ms, at a speed that follows how fast text arrives.

Consumes:
- Text chunks as they arrive, and a frame scheduler

Provides:
- Text in order at a steady rate
- An immediate flush, for an abort or before an event that must follow the text
- A quick drain that resolves once everything is shown

Invariants:
- Text is never cut inside a surrogate pair

State:
- Queue and speed estimate per pacer

Facts:
- Browsers stop frames in hidden or unfocused windows, so a timer takes over after 100 ms
- Emits are at least 12 ms apart, which spares fast displays needless renders
- Time comes from `performance.now()`, because the frame argument has another origin in some environments

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imported by

- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createTokenPacer`](#interface-createTokenPacer) | function | ×1 | ×1 |  | `src/frontend/features/chat/tokenPacer.ts:56-138` |
| [`TokenPacer`](#interface-TokenPacer) | interface | ×0 | ×0 |  | `src/frontend/features/chat/tokenPacer.ts:14-20` |

<a id="interface-createTokenPacer"></a>

**`createTokenPacer`** · `src/frontend/features/chat/tokenPacer.ts:56-138` · function · ×1 files · ×1 uses

```ts
export function createTokenPacer(emit: (text: string) => void, scheduler: Scheduler = browserScheduler): TokenPacer
```

<a id="interface-TokenPacer"></a>

**`TokenPacer`** · `src/frontend/features/chat/tokenPacer.ts:14-20` · interface · ×0 files · ×0 uses

```ts
export interface TokenPacer
```
