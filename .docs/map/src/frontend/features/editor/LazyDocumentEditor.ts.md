# `src/frontend/features/editor/LazyDocumentEditor.ts`

Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle.

Consumes:
- The document editor's module, fetched in the browser when the editor is first rendered

Provides:
- The document editor with the same props, for start page modules; it renders nothing until its code has arrived

Invariants:
- Must stay a module of its own: a static import of the document editor by a start page module undoes the split

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)
- [`src/frontend/hooks/lazyView.tsx`](../../hooks/lazyView.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](snapViews.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyDocumentEditor`](#interface-LazyDocumentEditor) | constant | ×3 | ×4 |  | `src/frontend/features/editor/LazyDocumentEditor.ts:6` |

<a id="interface-LazyDocumentEditor"></a>

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6` · constant · ×3 files · ×4 uses

```ts
export const LazyDocumentEditor
```
