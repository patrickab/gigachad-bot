# `src/frontend/features/chat/useProjectDocuments.ts`

Runs the chat's document picker (Alt+X): attaches documents, canvases or the project's architecture to a message.

Consumes:
- The shared document lists of the project and of all projects

Provides:
- Picker state and lists, and attaching the chosen document
- One text attachment holding all of the project's architecture sources
- One notice for a canvas or architecture that was not attached, or for windows a canvas picture leaves out, which the tab shows at the composer
- Adding a document to the project

Facts:
- A canvas is attached as a rendered image of its saved content, any other document as a live reference
- A canvas with windows and something to draw is attached and sets a notice that the windows are left out
- A canvas with no ink, text or images sets an error, as does a failed read, render or upload; the next choice clears error or notice
- A failed list, a failed live reference and a failed add to the project show no message
- The picker has closed before it attaches
- The shortcut works only in the active tab while its chat shows
- The architecture action is absent when the project has no architecture sources

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/attachToComposer.ts`](attachToComposer.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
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
| [`useProjectDocuments`](#interface-useProjectDocuments) | function | ×1 | ×1 | Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut. | `src/frontend/features/chat/useProjectDocuments.ts:22-111` |

<a id="interface-useProjectDocuments"></a>

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:22-111` · function · ×1 files · ×1 uses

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
