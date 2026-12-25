# `src/frontend/features/editor/architecture/ArchitectureDetails.tsx`

What the details panel of the architecture diagram says about the selected element or connection.

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionDetails`](#interface-ConnectionDetails) | function | ×1 | ×1 | A connection's label, its two ends and the relationships behind it. | `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:45-59` |
| [`ElementDetails`](#interface-ElementDetails) | function | ×1 | ×1 | An element's kind, full description and connections in both directions. | `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:19-42` |
| [`titleOf`](#interface-titleOf) | constant | ×1 | ×2 | The title of an element in the graph; a dangling id stands for itself. | `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:16` |

<a id="interface-ConnectionDetails"></a>

**`ConnectionDetails`** · `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:45-59` · function · ×1 files · ×1 uses

```tsx
export function ConnectionDetails({ connection, graph, onSelect }: DetailsProps & { connection: DiagramEdge })
```

A connection's label, its two ends and the relationships behind it.

<a id="interface-ElementDetails"></a>

**`ElementDetails`** · `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:19-42` · function · ×1 files · ×1 uses

```tsx
export function ElementDetails({ element, graph, onSelect }: DetailsProps & { element: DiagramNode })
```

An element's kind, full description and connections in both directions.

<a id="interface-titleOf"></a>

**`titleOf`** · `src/frontend/features/editor/architecture/ArchitectureDetails.tsx:16` · constant · ×1 files · ×2 uses

```tsx
export const titleOf
```

The title of an element in the graph; a dangling id stands for itself.
