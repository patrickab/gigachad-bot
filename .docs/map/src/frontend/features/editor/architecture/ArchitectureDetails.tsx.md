# `src/frontend/features/editor/architecture/ArchitectureDetails.tsx`

Fills the architecture diagram's details panel for the selected element or connection.

Consumes:
- The diagram graph of the open view

Provides:
- An element's kind, bullet points and connections, each leading to the other element
- A connection's label, both ends and number of relationships in the model
- An element's title, or its id when the graph lacks it

Facts:
- Connections the open view does not show are not listed

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionDetails`](#interface-ConnectionDetails) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:40-54` |
| [`ElementDetails`](#interface-ElementDetails) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:15-38` |
| [`titleOf`](#interface-titleOf) | constant | ×1 | ×2 | The title of an element in the graph; a dangling id stands for itself. | `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:13` |

<a id="interface-ConnectionDetails"></a>

**`ConnectionDetails`** · `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:40-54` · function · ×1 files · ×1 uses

```tsx
export function ConnectionDetails({ connection, graph, onSelect }: DetailsProps & { connection: DiagramEdge })
```

<a id="interface-ElementDetails"></a>

**`ElementDetails`** · `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:15-38` · function · ×1 files · ×1 uses

```tsx
export function ElementDetails({ element, graph, onSelect }: DetailsProps & { element: DiagramNode })
```

<a id="interface-titleOf"></a>

**`titleOf`** · `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:13` · constant · ×1 files · ×2 uses

```tsx
export const titleOf
```

The title of an element in the graph; a dangling id stands for itself.
