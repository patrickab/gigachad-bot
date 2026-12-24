# `src/frontend/features/editor/DocumentPicker.tsx`

Search window to attach a document, listing the current project's documents or those of all projects.

Feeds the shared file finder with the documents projects list, stored ones and files on disk alike, instead of the files of the mounted folders, shown under their document names. From the list of all documents a row can also be added to the current project.

Consumes:
- Both document lists from the caller; it loads nothing itself

Provides:
- Hands the picked document's path to the caller

State:
- The chosen scope, project first when there is a project, local to the component

Facts:
- The left arrow switches the scope only at the finder's top folder and while the search is empty; inside a folder it goes up
- The add button's click must not bubble, else the row is attached as well

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/FileViewer.tsx`](FileViewer.tsx.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentPicker`](#interface-DocumentPicker) | function | ×1 | ×1 | Searchable document list scoped to the project or all documents. Left arrow toggles scope. | `src/frontend/features/editor/DocumentPicker.tsx:21-70` |

<a id="interface-DocumentPicker"></a>

**`DocumentPicker`** · `src/frontend/features/editor/DocumentPicker.tsx:21-70` · function · ×1 files · ×1 uses

```tsx
export function DocumentPicker({
  projectSlug,
  projectDocuments,
  allDocuments,
  onAttach,
  onAddToProject,
  onClose,
}: DocumentPickerProps)
```

Searchable document list scoped to the project or all documents. Left arrow toggles scope.
