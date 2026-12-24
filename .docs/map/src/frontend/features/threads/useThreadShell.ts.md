# `src/frontend/features/threads/useThreadShell.ts`

Runs a shell command the user typed with `!` or `!!` in an agent thread's folder.

Consumes:
- The backend, which runs the command in the thread's folder

Provides:
- With `!` the output also goes to the agent with the next message; with `!!` it is only shown
- A refused run rejects with the reason

Facts:
- Nothing is returned here: the output appears in the transcript as its own part

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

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
