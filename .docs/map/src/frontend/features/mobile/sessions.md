# `src/frontend/features/mobile/sessions`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`SessionList.tsx`](sessions/SessionList.tsx.md)     | The phone's sessions list (`/m/sessions`): agent sessions and chats in one list, newest first, filtered by the server… |
| [`sessionEntries.ts`](sessions/sessionEntries.ts.md) | The rows of the phone's sessions list: agent sessions (`SessionRow`) and chat sessions (`ChatListing`) as one list,… |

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
