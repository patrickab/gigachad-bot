# `src/frontend/features/editor/LazyDocumentEditor.ts`

Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle.

Consumes:
- The document editor's module, fetched at first render and only in the browser

Provides:
- The document editor with the same props, for callers on the start page

Invariants:
- Must stay a module of its own: a static import of the document editor by a start page module undoes the split

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyDocumentEditor`](#interface-LazyDocumentEditor) | constant | ×1 | ×2 |  | `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` |

<a id="interface-LazyDocumentEditor"></a>

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyDocumentEditor
```
