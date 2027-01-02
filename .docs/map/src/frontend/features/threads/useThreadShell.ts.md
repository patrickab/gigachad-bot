# `src/frontend/features/threads/useThreadShell.ts`

Runs a shell command the user typed with `!` or `!!` in an agent thread's folder.

Consumes:
- The backend, which runs the command in the thread's folder

Provides:
- With `!` the output also goes to the agent with the next message; with `!!` it is only shown
- A refused run rejects with the reason

Facts:
- Nothing is returned here: the output reaches the transcript as the thread's `shell` UI-only part

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadShell`](#interface-useThreadShell) | function | ×2 | ×2 | Run `command` in the thread's folder. With `context` (`!`) the agent gets the output with the next message. | `src/frontend/features/threads/useThreadShell.ts:6-10` |

<a id="interface-useThreadShell"></a>

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:6-10` · function · ×2 files · ×2 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in the thread's folder. With `context` (`!`) the agent gets the output with the next message.
