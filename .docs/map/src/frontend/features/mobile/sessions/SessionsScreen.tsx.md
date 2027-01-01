# `src/frontend/features/mobile/sessions/SessionsScreen.tsx`

The phone's start screen: agent sessions and chats in one searchable, filterable list.

Consumes:
- The live thread list, the listing of all chats and the repositories
- The shared projects list, whose folders place a project's chats
- The content search of the list's entry module, while a query is entered

Provides:
- Grouping (needs you, working, pinned, then by age) and filtering by kind and project, done in the browser
- Each row's actions in a bottom sheet
- Starts `open_chat` or the session opening on a row's tap, records `search_sessions`

State:
- The picked project in a module variable: it outlives opening a session and coming back, not a reload

Facts:
- The header comment's decisions above the list are not rendered by this file
- The full thread and chat lists are downloaded although rows are shown 60 at a time
- Archived sessions are left out of the list and reachable through search
- Search results are not grouped
- Chats have no push: they are read again on each return to the foreground, aborting the read before
- A picked project falls back to all only once threads, chats, repositories and projects are all read
- Arriving here cancels the running session, chat and send interaction records, which the left view can no longer end
- The server address button shows only where the platform is the native app (`desktop`)

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SessionDot.tsx`](../../../components/ui/SessionDot.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](SessionActions.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](sessionEntries.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../settings/ServerAddress.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useDebouncedSearch.ts`](../../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/sessions/page.tsx`](../../../app/m/sessions/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionsScreen`](#interface-SessionsScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:125-192` |

<a id="interface-SessionsScreen"></a>

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:125-192` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```
