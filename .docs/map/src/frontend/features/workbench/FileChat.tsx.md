# `src/frontend/features/workbench/FileChat.tsx`

?

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/fileLead.ts`](fileLead.ts.md)
- [`src/frontend/features/workbench/useDocumentChat.ts`](useDocumentChat.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/LazyWorkbench.ts`](LazyWorkbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileChat`](#interface-FileChat) | function | ×0 | ×0 | The Pi chat of a file its owner only views, a PDF or a canvas: sessions, menu and New session like the workbench, no… | `src/frontend/features/workbench/FileChat.tsx:32-43` |

<a id="interface-FileChat"></a>

**`FileChat`** · `src/frontend/features/workbench/FileChat.tsx:32-43` · function · ×0 files · ×0 uses

```tsx
export function FileChat({ path, ...props }: FileChatProps & { path: string })
```

The Pi chat of a file its owner only views, a PDF or a canvas: sessions, menu and New session like the workbench, no editor.

- The backend resolves the file to read on disk (a stored PDF's library copy), nothing moves. A canvas stays stored, its key links its sessions
- Which session shows lives only in the file's links, the owner keeps no view state
