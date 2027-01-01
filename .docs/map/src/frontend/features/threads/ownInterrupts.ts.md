# `src/frontend/features/threads/ownInterrupts.ts`

Which sessions the user just stopped in this app: the thread list cannot tell a stopped run from a finished one.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imported by

- [`src/frontend/features/pi/sessionNews.ts`](../pi/sessionNews.ts.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isJustStoppedByUser`](#interface-isJustStoppedByUser) | function | ×1 | ×1 |  | `src/frontend/features/threads/ownInterrupts.ts:12-14` |
| [`noteOwnInterrupt`](#interface-noteOwnInterrupt) | function | ×1 | ×2 |  | `src/frontend/features/threads/ownInterrupts.ts:8-10` |

<a id="interface-isJustStoppedByUser"></a>

**`isJustStoppedByUser`** · `src/frontend/features/threads/ownInterrupts.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function isJustStoppedByUser(threadId: string): boolean
```

<a id="interface-noteOwnInterrupt"></a>

**`noteOwnInterrupt`** · `src/frontend/features/threads/ownInterrupts.ts:8-10` · function · ×1 files · ×2 uses

```ts
export function noteOwnInterrupt(threadId: string): void
```
