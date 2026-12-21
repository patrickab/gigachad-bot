# `src/frontend/features/mobile/sessions/SessionList.tsx`

The phone's sessions list (`/m/sessions`): agent sessions and chats in one list, newest first, filtered by the server…

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](sessionEntries.ts.md)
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
| [`SessionList`](#interface-SessionList) | function | ×1 | ×1 | Agent sessions and chats, newest first, searchable across both. | `src/frontend/features/mobile/sessions/SessionList.tsx:95-120` |

<a id="interface-SessionList"></a>

**`SessionList`** · `src/frontend/features/mobile/sessions/SessionList.tsx:95-120` · function · ×1 files · ×1 uses

```tsx
export function SessionList()
```

Agent sessions and chats, newest first, searchable across both.
