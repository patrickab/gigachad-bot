# `src/frontend/features/chat/ChatPicker.tsx`

The Alt+C chat picker: every chat of the login grouped by project, searchable, with a preview of the highlighted one.

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](ChatPreview.tsx.md)
- [`src/frontend/features/chat/useChatPicker.ts`](useChatPicker.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatPicker`](#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's… | `src/frontend/features/chat/ChatPicker.tsx:72-75` |
| [`groupByProject`](#interface-groupByProject) | function | ×0 | ×0 | One group per project (chats without one in "General"), groups ordered by their newest chat, chats newest first. | `src/frontend/features/chat/ChatPicker.tsx:30-43` |

<a id="interface-ChatPicker"></a>

**`ChatPicker`** · `src/frontend/features/chat/ChatPicker.tsx:72-75` · function · ×1 files · ×1 uses

```tsx
export function ChatPicker({ onOpenChat }: { onOpenChat: OpenChat })
```

Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's chat highlighted.

- Tab / Shift+Tab cycles the project filter: All, then projects by their newest chat
- No query: the chats grouped by project, the group with the newest chat first, chats newest first
- A query: chats whose title holds every word, each followed by its own content hits, then every content hit of the other chats, one row each
- Picking a chat opens it in the active tab, picking a hit reveals its pair and paints its match (`onOpenChat`)

<a id="interface-groupByProject"></a>

**`groupByProject`** · `src/frontend/features/chat/ChatPicker.tsx:30-43` · function · ×0 files · ×0 uses

```tsx
export function groupByProject(chats: readonly ChatListing[], projects: readonly ProjectListItem[]): PickerGroup<Entry>[]
```

One group per project (chats without one in "General"), groups ordered by their newest chat, chats newest first.
