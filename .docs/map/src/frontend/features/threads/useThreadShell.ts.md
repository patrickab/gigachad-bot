# `src/frontend/features/threads/useThreadShell.ts`

A thread's `!`/`!!` shell commands (contract pi-tab-threads, "Shell commands"): run in the thread's folder by the…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadShell`](#interface-useThreadShell) | function | ×1 | ×1 | Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused. | `src/frontend/features/threads/useThreadShell.ts:9-13` |

<a id="interface-useThreadShell"></a>

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused.
