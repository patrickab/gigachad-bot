# `src/frontend/features/pi/useThreadTurnActions.ts`

Fork, edit and delete actions of a Pi-tab thread's turns, gated by the thread's harness capabilities.

Fork is always offered. Edit and delete need capability `checkpoints` (`useThreadCapabilities`). They call removeTurn with `restoreFiles` true only when the harness has `fileRestore`; the Pi engine (pi-bare) lacks `fileRestore` and rejects a file restore, so under Pi edit and delete always send `restoreFiles: false`.

Consumes:
- useThreadActions, useThreadCapabilities from features/threads/useThread
- fetchBytes, ApiError from @/lib/client

Provides:
- useThreadTurnActions(threadId, openThread) -> {onFork, onEdit?, onDelete?}

Invariants:
- A thread whose harness declares no capabilities (a frozen thread) gets fork only
- The only frontend read of capability `fileRestore`

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadTurnActions`](#interface-useThreadTurnActions) | function | ×1 | ×1 | Fork, edit and delete for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place. | `src/frontend/features/pi/useThreadTurnActions.ts:72-76` |

<a id="interface-useThreadTurnActions"></a>

**`useThreadTurnActions`** · `src/frontend/features/pi/useThreadTurnActions.ts:72-76` · function · ×1 files · ×1 uses

```ts
export function useThreadTurnActions(threadId: string, openThread: (threadId: string) => void): ThreadTurnActions
```

Fork, edit and delete for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place.
