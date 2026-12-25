# `src/frontend/features/workbench/FileChat.tsx`

The agent chat beside a file that is only viewed, such as a PDF or a canvas.

Gives viewed files the same threads and menu as the workbench, without an editor. The backend first says which path the chat belongs to, then the shared chat panel takes over.

Consumes:
- The backend's preparation of the file, which resolves the path the agent reads

Provides:
- By default a new thread's first message names the file; the owner can supply its own wording

Facts:
- Preparing here moves nothing: a stored PDF resolves to its library copy, and a canvas stays stored with its key linking its threads
- The thread shown is remembered only in the file's links, not by the view that opened the chat

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/LazyWorkbench.ts`](LazyWorkbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileChat`](#interface-FileChat) | function | ×0 | ×0 | The chat of a file its owner only views, a PDF or a canvas: threads, menu and New session like the workbench, no editor. | `src/frontend/features/workbench/FileChat.tsx:36-48` |

<a id="interface-FileChat"></a>

**`FileChat`** · `src/frontend/features/workbench/FileChat.tsx:36-48` · function · ×0 files · ×0 uses

```tsx
export function FileChat({ path, ...props }: FileChatProps & { path: string })
```

The chat of a file its owner only views, a PDF or a canvas: threads, menu and New session like the workbench, no editor.

- The backend resolves the file to read on disk (a stored PDF's library copy), nothing moves. A canvas stays stored, its key links its threads
- Which thread shows lives only in the file's links, the owner keeps no view state
