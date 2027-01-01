# `src/frontend/features/editor/InsertVisual.tsx`

Picker that inserts a saved plot or diagram into the text being edited.

Consumes:
- The document lists of the edited text's project (without one, of all projects) and the global notes
- The file viewer's text of a saved diagram

Provides:
- A picked plot goes to `onPlot`, a diagram to `onDiagram`, and failures to `onError`
- A saved diagram reduced to its Mermaid or markmap fence, without the heading before it

Facts:
- Inserting takes a while, so the caller checks afterwards that the edited text is still the one shown

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/visualFiles.ts`](../../components/content/visualFiles.ts.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](../zettelkasten/NoteEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsertVisual`](#interface-InsertVisual) | function | ×3 | ×3 |  | `src/frontend/features/editor/InsertVisual.tsx:35-82` |
| [`loadDiagram`](#interface-loadDiagram) | function | ×3 | ×3 |  | `src/frontend/features/editor/InsertVisual.tsx:31-33` |
| [`fenceOf`](#interface-fenceOf) | function | ×0 | ×0 | The diagram's fence alone, without the heading a Mermaid document starts with. | `src/frontend/features/editor/InsertVisual.tsx:27-29` |

<a id="interface-InsertVisual"></a>

**`InsertVisual`** · `src/frontend/features/editor/InsertVisual.tsx:35-82` · function · ×3 files · ×3 uses

```tsx
export function InsertVisual({ projectSlug, onPlot, onDiagram, onError, isIconOnly = false }: InsertVisualProps)
```

<a id="interface-loadDiagram"></a>

**`loadDiagram`** · `src/frontend/features/editor/InsertVisual.tsx:31-33` · function · ×3 files · ×3 uses

```tsx
export async function loadDiagram(path: string): Promise<string>
```

<a id="interface-fenceOf"></a>

**`fenceOf`** · `src/frontend/features/editor/InsertVisual.tsx:27-29` · function · ×0 files · ×0 uses

```tsx
export function fenceOf(markdown: string): string
```

The diagram's fence alone, without the heading a Mermaid document starts with.
