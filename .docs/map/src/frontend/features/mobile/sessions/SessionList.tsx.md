# `src/frontend/features/mobile/sessions/SessionList.tsx`

The phone's start list: agent sessions and chats together, newest first, with a search by content, title and folder.

Consumes:
- The live agent session rows and statuses shared with the desktop
- The list of all chats, which the backend does not push
- The combined search over threads and chats

Provides:
- Links into the phone's thread and chat pages
- Archived agent sessions show in search results only, where their row menu restores them

State:
- Chats, their load error and the search text, in component state

Facts:
- Chats are re-read only when the app returns to the foreground, so a chat started elsewhere can be missing until then
- The search field uses 16 px text because iOS zooms into smaller inputs

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/sessions/OpenAsks.tsx`](OpenAsks.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](SessionActions.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](sessionEntries.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useDebouncedSearch.ts`](../../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/sessions/page.tsx`](../../../app/m/sessions/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionList`](#interface-SessionList) | function | ×1 | ×1 | Agent sessions and chats under their groups, newest first in each, searchable across both. | `src/frontend/features/mobile/sessions/SessionList.tsx:107-149` |

<a id="interface-SessionList"></a>

**`SessionList`** · `src/frontend/features/mobile/sessions/SessionList.tsx:107-149` · function · ×1 files · ×1 uses

```tsx
export function SessionList()
```

Agent sessions and chats under their groups, newest first in each, searchable across both.
