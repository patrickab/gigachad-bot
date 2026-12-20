# `src/frontend/features/chat/useFilePicker.ts`

The mounted-file picker of a chat: listing the roots, opening a file standalone in an empty chat, else staging it.

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/attachToComposer.ts`](attachToComposer.ts.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](composer/ChatInput.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFilePicker`](#interface-useFilePicker) | function | ×1 | ×1 | Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer… | `src/frontend/features/chat/useFilePicker.ts:21-71` |
| [`StandaloneFile`](#interface-StandaloneFile) | type | ×0 | ×0 | A picked file opened on its own: a PDF viewer or a text editor. | `src/frontend/features/chat/useFilePicker.ts:15` |

<a id="interface-useFilePicker"></a>

**`useFilePicker`** · `src/frontend/features/chat/useFilePicker.ts:21-71` · function · ×1 files · ×1 uses

```ts
export function useFilePicker({ hasMessages, chatInputRef, track, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  /** Opens a picked notebook in a tab, it has no overlay form. */
  onOpenItem: (item: WorkspaceItem) => void
})
```

Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer otherwise.

<a id="interface-StandaloneFile"></a>

**`StandaloneFile`** · `src/frontend/features/chat/useFilePicker.ts:15` · type · ×0 files · ×0 uses

```ts
export type StandaloneFile
```

A picked file opened on its own: a PDF viewer or a text editor.
