# `src/frontend/features/mobile/sessions`

The phone's start list: agent sessions and chats in one list, newest first, searchable by content.

Agent sessions and chats come from separate sources, and this directory merges them into one kind of row that links to the phone's thread or chat page. Agent sessions arrive live, as on the desktop; the backend does not push chats, so they are read when the list opens and again when the app returns to the foreground. A search asks the backend's thread search and chat search at once and fails as a whole if either fails.

## Where to change

- Change how search hits are matched to rows, merged or sorted: `src/frontend/features/mobile/sessions/sessionEntries.ts`
- Make new chats appear while the list stays open: `src/frontend/features/mobile/sessions/SessionList.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`SessionList.tsx`](sessions/SessionList.tsx.md)     | The phone's start list: agent sessions and chats together, newest first, with a search over their content. |
| [`sessionEntries.ts`](sessions/sessionEntries.ts.md) | Merges agent sessions, chats and search hits into the one list the phone shows. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)

## Imported by

- [`src/frontend/app/m/sessions/`](../../app/m/sessions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionList`](sessions/SessionList.tsx.md#interface-SessionList) | function | ×1 | ×1 | Agent sessions and chats, newest first, searchable across both. | `src/frontend/features/mobile/sessions/SessionList.tsx:79-103` |

**`SessionList`** · `src/frontend/features/mobile/sessions/SessionList.tsx:79-103` · function · ×1 files · ×1 uses

```tsx
export function SessionList()
```

Agent sessions and chats, newest first, searchable across both.
