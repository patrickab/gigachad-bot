# `src/frontend/features/settings/NetworkMap.tsx`

The gigachad network as a read-only React Flow surface: this host in the middle, the workhorses left of it, the other…

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/MachinesWindow.tsx`](MachinesWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NetworkMachine`](#interface-NetworkMachine) | interface | ×1 | ×1 | One machine as the map draws it. | `src/frontend/features/settings/NetworkMap.tsx:19-30` |
| [`NetworkMap`](#interface-NetworkMap) | function | ×1 | ×1 |  | `src/frontend/features/settings/NetworkMap.tsx:129-171` |
| [`placeMachines`](#interface-placeMachines) | function | ×0 | ×0 | Where each machine lies: workhorses, this host, the other hosts; a column without machines takes no room, each is… | `src/frontend/features/settings/NetworkMap.tsx:115-127` |

<a id="interface-NetworkMachine"></a>

**`NetworkMachine`** · `src/frontend/features/settings/NetworkMap.tsx:19-30` · interface · ×1 files · ×1 uses

```tsx
export interface NetworkMachine
```

One machine as the map draws it.

<a id="interface-NetworkMap"></a>

**`NetworkMap`** · `src/frontend/features/settings/NetworkMap.tsx:129-171` · function · ×1 files · ×1 uses

```tsx
export function NetworkMap({ machines, selectedId, onSelect }: {
  machines: readonly NetworkMachine[]
  selectedId: string | null
  onSelect: (id: string | null) => void
})
```

<a id="interface-placeMachines"></a>

**`placeMachines`** · `src/frontend/features/settings/NetworkMap.tsx:115-127` · function · ×0 files · ×0 uses

```tsx
export function placeMachines(machines: readonly NetworkMachine[]): Map<string, { x: number; y: number }>
```

Where each machine lies: workhorses, this host, the other hosts; a column without machines takes no room, each is centred.
