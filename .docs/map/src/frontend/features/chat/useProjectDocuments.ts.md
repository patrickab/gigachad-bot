# `src/frontend/features/chat/useProjectDocuments.ts`

The document picker of a chat: project and global document lists, selection into attachments, the Alt+X shortcut.

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/attachToComposer.ts`](attachToComposer.ts.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](composer/ChatInput.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../../lib/canvasRender.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useProjectDocuments`](#interface-useProjectDocuments) | function | ×1 | ×1 | Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut. | `src/frontend/features/chat/useProjectDocuments.ts:22-106` |

<a id="interface-useProjectDocuments"></a>

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:22-106` · function · ×1 files · ×1 uses

```ts
export function useProjectDocuments({
  isActive,
  chatShown,
  projectSlug,
  chatId,
  chatInputRef,
  track,
}: {
  isActive: boolean
  chatShown: boolean
  projectSlug: string | null
  chatId: string
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
})
```

Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut.
