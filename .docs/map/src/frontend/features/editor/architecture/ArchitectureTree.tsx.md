# `src/frontend/features/editor/architecture/ArchitectureTree.tsx`

The architecture window's tree of systems, modules and saved views, with create, rename and delete.

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](useArchitectureView.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureTree`](#interface-ArchitectureTree) | function | ×1 | ×1 | The project's architecture as files: systems (a folder whose own file declares one system) with their modules, saved… | `src/frontend/features/editor/architecture/ArchitectureTree.tsx:20-91` |

<a id="interface-ArchitectureTree"></a>

**`ArchitectureTree`** · `src/frontend/features/editor/architecture/ArchitectureTree.tsx:20-91` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureTree({ slug, workspace, current, onOpen, mutate, floating }: {
  slug: string
  workspace: ArchitectureWorkspace
  current: string
  onOpen: (file: string) => void
  mutate: Mutate
  /** A card like the app sidebar; otherwise a flat column inside a small window. */
  floating: boolean
})
```

The project's architecture as files: systems (a folder whose own file declares
one system) with their modules, saved views, and anything else hand-written.
Creating writes LikeC4 from templates; deleting a system takes its modules
along, and the server drops the connections and view entries naming them.
A deleted row leaves the tree at once, but its files (and so the diagram) stay
until the delete commits when the undo window closes.
