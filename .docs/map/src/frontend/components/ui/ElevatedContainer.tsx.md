# `src/frontend/components/ui/ElevatedContainer.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/BoardColumn.tsx`](BoardColumn.tsx.md)
- [`src/frontend/components/ui/ContainerCard.tsx`](ContainerCard.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](../../features/pi/BrainstormCards.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ElevatedContainer`](#interface-ElevatedContainer) | function | ×6 | ×18 | A surface whose background climbs one `ELEVATION_LADDER` rung per nesting level. | `src/frontend/components/ui/ElevatedContainer.tsx:24-45` |
| [`ElevationProvider`](#interface-ElevationProvider) | function | ×2 | ×4 | Reset the nesting level for the outermost `ElevatedContainer`s below: to zero (--paper), or to `base`. | `src/frontend/components/ui/ElevatedContainer.tsx:13-15` |

<a id="interface-ElevatedContainer"></a>

**`ElevatedContainer`** · `src/frontend/components/ui/ElevatedContainer.tsx:24-45` · function · ×6 files · ×18 uses

```tsx
export function ElevatedContainer({ hoverLift = false, className, children, ref, ...props }: ElevatedContainerProps)
```

A surface whose background climbs one `ELEVATION_LADDER` rung per nesting level.

<a id="interface-ElevationProvider"></a>

**`ElevationProvider`** · `src/frontend/components/ui/ElevatedContainer.tsx:13-15` · function · ×2 files · ×4 uses

```tsx
export function ElevationProvider({ base = 0, children }: { base?: number; children: React.ReactNode })
```

Reset the nesting level for the outermost `ElevatedContainer`s below: to zero (--paper), or to `base`.
