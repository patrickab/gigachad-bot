# `src/frontend/features/mobile/sessions/SessionsScreen.tsx`

The phone's sessions list (`/m/sessions`): agent sessions and chats in one list, what waits and what runs first, then…

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/sessions/OpenAsks.tsx`](OpenAsks.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](SessionActions.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](sessionEntries.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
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
| [`SessionsScreen`](#interface-SessionsScreen) | function | ×1 | ×1 | Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and… | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:115-172` |

<a id="interface-SessionsScreen"></a>

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:115-172` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```

Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and project.
