# `src/frontend/features/editor/architecture/useNodeClipboard.ts`

Keyboard copy, paste and duplicate for the selected cards of the architecture diagram.

Consumes:
- The selection flags of the live diagram nodes, and the nodes themselves from the graph

Provides:
- Copies added to the graph; their sources are deselected, but the copies do not end up selected, since they are not among the live diagram nodes yet when the selection is set

Invariants:
- Shortcuts act only in the shown tab and never while the user types in a field

State:
- The copied nodes as a snapshot, per surface; nothing reaches the system clipboard

Facts:
- A paste works after the originals were edited or deleted
- Each paste becomes the next one's source, so repeated pastes walk diagonally instead of stacking
- The listener is on the window, so it is not limited to key presses inside the diagram

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](graphEdits.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useNodeClipboard`](#interface-useNodeClipboard) | function | ×1 | ×1 | Ctrl+C, Ctrl+V and Ctrl+D on the surface's selected nodes, while `enabled` and the tab is shown. | `src/frontend/features/editor/architecture/useNodeClipboard.ts:10-53` |

<a id="interface-useNodeClipboard"></a>

**`useNodeClipboard`** · `src/frontend/features/editor/architecture/useNodeClipboard.ts:10-53` · function · ×1 files · ×1 uses

```ts
export function useNodeClipboard({ graphRef, nodes, emit, selectNodes, enabled }: {
  graphRef: RefObject<DiagramGraph>
  /** The flow nodes, whose `selected` flags name the selection. */
  nodes: readonly GraphFlowNode[]
  emit: (patch: Partial<DiagramGraph>) => void
  selectNodes: (ids: ReadonlySet<string>) => void
  enabled: boolean
})
```

Ctrl+C, Ctrl+V and Ctrl+D on the surface's selected nodes, while `enabled` and the tab is shown.
