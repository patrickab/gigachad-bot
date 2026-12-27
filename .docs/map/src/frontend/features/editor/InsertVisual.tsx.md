# `src/frontend/features/editor/InsertVisual.tsx`

The picker that puts a saved visual (`VisualActions.tsx`) into the text being edited: a plot as a still image, a…

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/visualFiles.ts`](../../components/content/visualFiles.ts.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)

## Imported by

- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](../zettelkasten/NoteEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsertVisual`](#interface-InsertVisual) | function | ×2 | ×2 |  | `src/frontend/features/editor/InsertVisual.tsx:37-84` |
| [`loadDiagram`](#interface-loadDiagram) | function | ×2 | ×2 | The Markdown of the saved diagram at `path`. | `src/frontend/features/editor/InsertVisual.tsx:33-35` |
| [`fenceOf`](#interface-fenceOf) | function | ×0 | ×0 | A saved diagram's fence, without the heading a Mermaid document starts with. | `src/frontend/features/editor/InsertVisual.tsx:28-30` |

<a id="interface-InsertVisual"></a>

**`InsertVisual`** · `src/frontend/features/editor/InsertVisual.tsx:37-84` · function · ×2 files · ×2 uses

```tsx
export function InsertVisual({ projectSlug, onPlot, onDiagram, onError }: InsertVisualProps)
```

<a id="interface-loadDiagram"></a>

**`loadDiagram`** · `src/frontend/features/editor/InsertVisual.tsx:33-35` · function · ×2 files · ×2 uses

```tsx
export async function loadDiagram(path: string): Promise<string>
```

The Markdown of the saved diagram at `path`.

<a id="interface-fenceOf"></a>

**`fenceOf`** · `src/frontend/features/editor/InsertVisual.tsx:28-30` · function · ×0 files · ×0 uses

```tsx
export function fenceOf(markdown: string): string
```

A saved diagram's fence, without the heading a Mermaid document starts with.
