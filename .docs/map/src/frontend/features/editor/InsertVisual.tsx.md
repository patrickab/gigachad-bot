# `src/frontend/features/editor/InsertVisual.tsx`

The picker of saved plots and diagrams to insert into the edited text: those of its project and the global ones,…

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
| [`InsertVisual`](#interface-InsertVisual) | function | ×2 | ×2 |  | `src/frontend/features/editor/InsertVisual.tsx:33-80` |
| [`loadDiagram`](#interface-loadDiagram) | function | ×2 | ×2 |  | `src/frontend/features/editor/InsertVisual.tsx:29-31` |
| [`fenceOf`](#interface-fenceOf) | function | ×0 | ×0 | The diagram's fence alone, without the heading a Mermaid document starts with. | `src/frontend/features/editor/InsertVisual.tsx:25-27` |

<a id="interface-InsertVisual"></a>

**`InsertVisual`** · `src/frontend/features/editor/InsertVisual.tsx:33-80` · function · ×2 files · ×2 uses

```tsx
export function InsertVisual({ projectSlug, onPlot, onDiagram, onError }: InsertVisualProps)
```

<a id="interface-loadDiagram"></a>

**`loadDiagram`** · `src/frontend/features/editor/InsertVisual.tsx:29-31` · function · ×2 files · ×2 uses

```tsx
export async function loadDiagram(path: string): Promise<string>
```

<a id="interface-fenceOf"></a>

**`fenceOf`** · `src/frontend/features/editor/InsertVisual.tsx:25-27` · function · ×0 files · ×0 uses

```tsx
export function fenceOf(markdown: string): string
```

The diagram's fence alone, without the heading a Mermaid document starts with.
