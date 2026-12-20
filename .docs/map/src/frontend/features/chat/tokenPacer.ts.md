# `src/frontend/features/chat/tokenPacer.ts`

Jitter buffer for streamed text: chunks go in as they arrive, `emit` gets them at a steady pace.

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
