# `src/frontend/contexts/ProjectContext.tsx`

?

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](../lib/backend/fileEvents.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../lib/backend/resources.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../lib/domain/projects.ts.md)
- [`src/frontend/lib/resource.ts`](../lib/resource.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/useAttachmentLabel.ts`](../features/chat/useAttachmentLabel.ts.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useFileRename.ts`](../features/navigation/useFileRename.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](../features/navigation/useProjectActions.ts.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDisplayName`](#interface-useDisplayName) | function | ×8 | ×8 | `(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider. | `src/frontend/contexts/ProjectContext.tsx:37-40` |
| [`useProject`](#interface-useProject) | function | ×4 | ×4 |  | `src/frontend/contexts/ProjectContext.tsx:30-32` |
| [`useRenameDocument`](#interface-useRenameDocument) | function | ×3 | ×3 | Rename `path` of project `slug` (a note when empty), read the projects again so every view shows the new name, and… | `src/frontend/contexts/ProjectContext.tsx:43-54` |
| [`ProjectProvider`](#interface-ProjectProvider) | function | ×1 | ×2 | Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`,… | `src/frontend/contexts/ProjectContext.tsx:57-91` |

<a id="interface-useDisplayName"></a>

**`useDisplayName`** · `src/frontend/contexts/ProjectContext.tsx:37-40` · function · ×8 files · ×8 uses

```tsx
export function useDisplayName(): (slug: string | null | undefined, path: string) => string | undefined
```

`(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider.

<a id="interface-useProject"></a>

**`useProject`** · `src/frontend/contexts/ProjectContext.tsx:30-32` · function · ×4 files · ×4 uses

```tsx
export function useProject(): ProjectContextState
```

<a id="interface-useRenameDocument"></a>

**`useRenameDocument`** · `src/frontend/contexts/ProjectContext.tsx:43-54` · function · ×3 files · ×3 uses

```tsx
export function useRenameDocument(): (slug: string, path: string, name: string) => Promise<RenamedDocument>
```

Rename `path` of project `slug` (a note when empty), read the projects again so every view shows the new name, and announce a moved file and the files rewritten to follow it.

<a id="interface-ProjectProvider"></a>

**`ProjectProvider`** · `src/frontend/contexts/ProjectContext.tsx:57-91` · function · ×1 files · ×2 uses

```tsx
export function ProjectProvider({ children }: { children: ReactNode })
```

Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`, never provider state.
