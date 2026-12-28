# `src/frontend/features/threads/useThreadCommands.ts`

The slash commands one agent thread offers, read only when asked for: reading them starts the thread's harness process.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadCommands`](#interface-useThreadCommands) | function | ×1 | ×1 |  | `src/frontend/features/threads/useThreadCommands.ts:27-51` |
| [`ThreadCommands`](#interface-ThreadCommands) | interface | ×0 | ×0 |  | `src/frontend/features/threads/useThreadCommands.ts:17-25` |

<a id="interface-useThreadCommands"></a>

**`useThreadCommands`** · `src/frontend/features/threads/useThreadCommands.ts:27-51` · function · ×1 files · ×1 uses

```ts
export function useThreadCommands(threadId: ThreadId): ThreadCommands
```

<a id="interface-ThreadCommands"></a>

**`ThreadCommands`** · `src/frontend/features/threads/useThreadCommands.ts:17-25` · interface · ×0 files · ×0 uses

```ts
export interface ThreadCommands
```
