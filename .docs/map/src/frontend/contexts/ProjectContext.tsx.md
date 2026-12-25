# `src/frontend/contexts/ProjectContext.tsx`

Gives the app its project list and the actions to create, rename, archive and delete projects.

Every change goes to the backend and then re-reads the shared project list, so all views show the same names. It does not say which project a chat belongs to: that is stored on the tab.

Consumes:
- The shared project list resource and the project endpoints of the API client

Provides:
- Project mutations that resolve only after the shared list was read again or that read failed, which keeps the old list
- The display name a project gives a file, for any component

Invariants:
- A chat's project is the tab's `projectSlug`, never state of this provider
- Deleting a project, or renaming it to a new slug, forgets the cached documents of the old slug

Facts:
- Display names also work outside the provider, where there are none; the project actions throw there

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../lib/domain/projects.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/conversation/useAttachmentLabel.ts`](../features/conversation/useAttachmentLabel.ts.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../features/editor/snapViews.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](../features/navigation/useProjectActions.ts.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDisplayName`](#interface-useDisplayName) | function | ×9 | ×9 | `(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider. | `src/frontend/contexts/ProjectContext.tsx:33-36` |
| [`useProject`](#interface-useProject) | function | ×4 | ×4 |  | `src/frontend/contexts/ProjectContext.tsx:26-28` |
| [`ProjectProvider`](#interface-ProjectProvider) | function | ×1 | ×2 | Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`,… | `src/frontend/contexts/ProjectContext.tsx:39-73` |

<a id="interface-useDisplayName"></a>

**`useDisplayName`** · `src/frontend/contexts/ProjectContext.tsx:33-36` · function · ×9 files · ×9 uses

```tsx
export function useDisplayName(): (slug: string | null | undefined, path: string) => string | undefined
```

`(slug, path)` to the display name project `slug` gives its file `path`; none outside a ProjectProvider.

<a id="interface-useProject"></a>

**`useProject`** · `src/frontend/contexts/ProjectContext.tsx:26-28` · function · ×4 files · ×4 uses

```tsx
export function useProject(): ProjectContextState
```

<a id="interface-ProjectProvider"></a>

**`ProjectProvider`** · `src/frontend/contexts/ProjectContext.tsx:39-73` · function · ×1 files · ×2 uses

```tsx
export function ProjectProvider({ children }: { children: ReactNode })
```

Binds the project mutations to the shared project list. Which project a chat belongs to is the tab's `projectSlug`, never provider state.
