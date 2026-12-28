# `src/frontend/features/chat/useFilePicker.ts`

Runs the chat's picker for files on the host: opens the file from an empty chat, attaches it to a started one.

File roots are host folders the backend makes available. In an empty chat the picked file becomes the tab's document item; in a started chat it is attached to the composer.

Consumes:
- Whether file roots are configured, and their file listing
- The caller's way to open an item in a tab
- The caller's setter for the composer's notice

Provides:
- Picker state and the file listing

Facts:
- Files are listed only when the picker opens, since listing walks every root; startup needs only whether roots exist
- In a started chat the file joins the next message, never one already sent
- A failed listing or attach is told as the composer's notice
- A failed listing keeps the previous files; without an earlier listing the picker closes, else it would load forever

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/attachToComposer.ts`](attachToComposer.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFilePicker`](#interface-useFilePicker) | function | ×1 | ×1 | `tell` sets the composer's notice, an empty one clears it. | `src/frontend/features/chat/useFilePicker.ts:20-60` |

<a id="interface-useFilePicker"></a>

**`useFilePicker`** · `src/frontend/features/chat/useFilePicker.ts:20-60` · function · ×1 files · ×1 uses

```ts
export function useFilePicker({ hasMessages, chatInputRef, track, tell, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  tell: (notice: string) => void
  onOpenItem: (item: WorkspaceItem) => void
})
```

`tell` sets the composer's notice, an empty one clears it.
