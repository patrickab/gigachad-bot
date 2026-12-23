# `src/frontend/features/pi/SessionInbox.tsx`

The sidebar's inbox: the sessions of the last hour and those waiting for the user, as the cards the Alt+A panel shows,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/SessionCard.tsx`](SessionCard.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](../navigation/Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionInbox`](#interface-SessionInbox) | function | ×1 | ×1 | Lists the sessions waiting for the user or changed within `INBOX_AGE_MS`, none archived, newest first; nothing without… | `src/frontend/features/pi/SessionInbox.tsx:18-64` |

<a id="interface-SessionInbox"></a>

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:18-64` · function · ×1 files · ×1 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void })
```

Lists the sessions waiting for the user or changed within `INBOX_AGE_MS`, none archived, newest first; nothing without one.
