# `src/frontend/features/threads/useThreadSubagents.ts`

Gives components the subagents an agent thread started, ended ones included, kept current while the list is shown.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/threads/ThreadAgents.tsx`](ThreadAgents.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSubagents`](#interface-useThreadSubagents) | function | ×2 | ×4 | Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works. | `src/frontend/features/threads/useThreadSubagents.ts:33-48` |

<a id="interface-useThreadSubagents"></a>

**`useThreadSubagents`** · `src/frontend/features/threads/useThreadSubagents.ts:33-48` · function · ×2 files · ×4 uses

```ts
export function useThreadSubagents(threadId: string): readonly Subagent[]
```

Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works.
