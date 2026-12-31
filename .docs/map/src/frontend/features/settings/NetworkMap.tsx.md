# `src/frontend/features/settings/NetworkMap.tsx`

Draws the user's machines as a read-only map showing each one's state and free resources.

This host stands in the middle, workhorses (machines that take jobs) to the left and other hosts to the right. A card shows free cores, memory and GPUs where known and is selected by pressing it; the caller holds the selection.

Consumes:
- The machines with their state, tone and status figures, handed in by the caller
- React Flow, used for panning and zooming only

Provides:
- The network map, which reports a pressed card, or null for a press on the empty pane
- The column placement of machines, as a function on its own

Invariants:
- The card and line types stay module-level, else React Flow remounts every card on each render
- Dragging, connecting and React Flow's own selection stay off: the cards' buttons take presses and keys

Facts:
- The view is framed again when the number of machines or the box size changes, not on new figures or a selection
- A line is dashed unless its machine's tone is `done`
- The columns assume the current machine is not a workhorse: one would be counted in two columns

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](../../hooks/useWheelGestures.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/MachinesWindow.tsx`](MachinesWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NetworkMachine`](#interface-NetworkMachine) | interface | ×1 | ×1 |  | `src/frontend/features/settings/NetworkMap.tsx:18-27` |
| [`NetworkMap`](#interface-NetworkMap) | function | ×1 | ×1 |  | `src/frontend/features/settings/NetworkMap.tsx:125-180` |
| [`placeMachines`](#interface-placeMachines) | function | ×0 | ×0 | Columns of workhorses, this host and other hosts, each centred; an empty column takes no room. | `src/frontend/features/settings/NetworkMap.tsx:111-123` |

<a id="interface-NetworkMachine"></a>

**`NetworkMachine`** · `src/frontend/features/settings/NetworkMap.tsx:18-27` · interface · ×1 files · ×1 uses

```tsx
export interface NetworkMachine
```

<a id="interface-NetworkMap"></a>

**`NetworkMap`** · `src/frontend/features/settings/NetworkMap.tsx:125-180` · function · ×1 files · ×1 uses

```tsx
export function NetworkMap({ machines, selectedId, onSelect }: {
  machines: readonly NetworkMachine[]
  selectedId: string | null
  onSelect: (id: string | null) => void
})
```

<a id="interface-placeMachines"></a>

**`placeMachines`** · `src/frontend/features/settings/NetworkMap.tsx:111-123` · function · ×0 files · ×0 uses

```tsx
export function placeMachines(machines: readonly NetworkMachine[]): Map<string, { x: number; y: number }>
```

Columns of workhorses, this host and other hosts, each centred; an empty column takes no room.
