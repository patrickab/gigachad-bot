# `src/frontend/features/pi/session-page/useSessionLog.ts`

The reports and decisions of a session, kept current.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSessionLog`](#interface-useSessionLog) | function | ×3 | ×3 | Read when the thread changes while `isActive`, and at once when a message settled a decision. A failed read keeps the… | `src/frontend/features/pi/session-page/useSessionLog.ts:23-56` |

<a id="interface-useSessionLog"></a>

**`useSessionLog`** · `src/frontend/features/pi/session-page/useSessionLog.ts:23-56` · function · ×3 files · ×3 uses

```ts
export function useSessionLog(threadId: string, isActive: boolean): Omit<HeldLog, "threadId">
```

Read when the thread changes while `isActive`, and at once when a message settled a decision. A failed read keeps the value.
No log is shown for a thread that lists hide, whose changes the backend does not announce.
