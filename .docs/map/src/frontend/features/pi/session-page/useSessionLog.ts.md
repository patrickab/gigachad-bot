# `src/frontend/features/pi/session-page/useSessionLog.ts`

The reports and decisions of a session, kept current.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](../../../hooks/useRefreshed.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSessionLog`](#interface-useSessionLog) | function | ×2 | ×2 | Read anew while `isActive`, and at once when a message settled a decision. | `src/frontend/features/pi/session-page/useSessionLog.ts:11-14` |

<a id="interface-useSessionLog"></a>

**`useSessionLog`** · `src/frontend/features/pi/session-page/useSessionLog.ts:11-14` · function · ×2 files · ×2 uses

```ts
export function useSessionLog(threadId: string, isActive: boolean)
```

Read anew while `isActive`, and at once when a message settled a decision.
