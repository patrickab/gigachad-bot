# `src/frontend/lib/backend/tokenPacer.ts`

Jitter buffer for streamed text: chunks go in as they arrive, `emit` gets them at a steady pace.

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imported by

- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createTokenPacer`](#interface-createTokenPacer) | function | ×1 | ×1 |  | `src/frontend/lib/backend/tokenPacer.ts:56-138` |
| [`TokenPacer`](#interface-TokenPacer) | interface | ×0 | ×0 |  | `src/frontend/lib/backend/tokenPacer.ts:14-20` |

<a id="interface-createTokenPacer"></a>

**`createTokenPacer`** · `src/frontend/lib/backend/tokenPacer.ts:56-138` · function · ×1 files · ×1 uses

```ts
export function createTokenPacer(emit: (text: string) => void, scheduler: Scheduler = browserScheduler): TokenPacer
```

<a id="interface-TokenPacer"></a>

**`TokenPacer`** · `src/frontend/lib/backend/tokenPacer.ts:14-20` · interface · ×0 files · ×0 uses

```ts
export interface TokenPacer
```
