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
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ElevatedContainer`](#interface-ElevatedContainer) | function | ×5 | ×14 |  | `src/frontend/components/ui/ElevatedContainer.tsx:22-43` |
| [`ElevationProvider`](#interface-ElevationProvider) | function | ×3 | ×6 | Starts the nesting of the containers below at `base`. | `src/frontend/components/ui/ElevatedContainer.tsx:13-15` |

<a id="interface-ElevatedContainer"></a>

**`ElevatedContainer`** · `src/frontend/components/ui/ElevatedContainer.tsx:22-43` · function · ×5 files · ×14 uses

```tsx
export function ElevatedContainer({ hoverLift = false, className, children, ref, ...props }: ElevatedContainerProps)
```

<a id="interface-ElevationProvider"></a>

**`ElevationProvider`** · `src/frontend/components/ui/ElevatedContainer.tsx:13-15` · function · ×3 files · ×6 uses

```tsx
export function ElevationProvider({ base = 0, children }: { base?: number; children: React.ReactNode })
```

Starts the nesting of the containers below at `base`.
