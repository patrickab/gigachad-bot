# `src/frontend/components/ui/ElevatedContainer.tsx`

A surface that gets a brighter fill the deeper it is nested, giving cards and panels consistent depth.

Provides:
- Fill and shadow chosen from the nesting level, so callers never pick a surface colour by hand
- A way to restart or shift the level for a subtree, e.g. one already drawn on a raised panel

Invariants:
- Level one must keep the same fill as the other surface panels (sidebar, composer)

State:
- The nesting level travels down through React context

Facts:
- Nesting deeper than the ladder stays at its brightest step
- Portals keep the level of where they are rendered in React, not in the DOM

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/BoardColumn.tsx`](BoardColumn.tsx.md)
- [`src/frontend/components/ui/ContainerCard.tsx`](ContainerCard.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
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
