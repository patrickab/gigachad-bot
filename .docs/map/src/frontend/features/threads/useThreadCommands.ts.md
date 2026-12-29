# `src/frontend/features/threads/useThreadCommands.ts`

Reads the slash commands an agent thread offers, only once they are asked for.

Reading them starts the thread's harness process (the agent program), so a mere view of the thread must not do it.

Consumes:
- The backend's command list of a thread

Provides:
- The commands, empty until read, with a loading flag
- A request that reads once per thread, and an awaitable read that tries again after a failure

State:
- The latest request per hook instance; another thread id starts over

Facts:
- The fire-and-forget request does not retry a failed read, and the failure is not exposed to the caller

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
