# `src/frontend/features/editor/architecture/useNodeClipboard.ts`

Keyboard copy, paste and duplicate for the selected cards of the architecture diagram.

Consumes:
- The selection flags of the live diagram nodes, and the nodes themselves from the graph
- A `selectCopies` callback that selects the copies once the emitted graph is drawn, since their diagram nodes do not exist yet
- The key scope around the surface, which says whose a key press is

Provides:
- Copies added to the graph and named to the surface for selection
- No copy of a card outside every element where top-level drawing is off (a saved view); cards inside a frame are still copied

Invariants:
- Shortcuts act only in the shown tab, while enabled, and never while the user types in a field

State:
- The copied nodes as a snapshot, per surface; nothing reaches the system clipboard

Facts:
- A paste works after the originals were edited or deleted
- Each paste that adds cards becomes the next one's source, so repeated pastes walk diagonally instead of stacking
- The listener is on the window and takes the presses that belong to the surface's key scope (a box with its own keys, or the app outside every box), not only presses inside the diagram

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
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
| [`useNodeClipboard`](#interface-useNodeClipboard) | function | ×1 | ×1 | Ctrl+C, Ctrl+V and Ctrl+D on the surface's selected nodes, while `enabled` and the tab is shown, for presses in the… | `src/frontend/features/editor/architecture/useNodeClipboard.ts:13-61` |

<a id="interface-useNodeClipboard"></a>

**`useNodeClipboard`** · `src/frontend/features/editor/architecture/useNodeClipboard.ts:13-61` · function · ×1 files · ×1 uses

```ts
export function useNodeClipboard({ graphRef, nodes, emit, selectCopies, topLevelDrawing, enabled }: {
  graphRef: RefObject<DiagramGraph>
  /** The flow nodes, whose `selected` flags name the selection. */
  nodes: readonly GraphFlowNode[]
  emit: (patch: Partial<DiagramGraph>) => void
  /** Selects these nodes, and nothing else, once the emitted graph is drawn. */
  selectCopies: (ids: ReadonlySet<string>) => void
  topLevelDrawing: boolean
  enabled: boolean
})
```

Ctrl+C, Ctrl+V and Ctrl+D on the surface's selected nodes, while `enabled` and the tab is shown, for presses in the surface's own `KeyScope`.
