# `src/frontend/components/ui/snap-view/magnet.ts`

Works out where a dragged view would land (tab, side panel or sidebar) and how strongly edges pull.

Consumes:
- The visible `main` element and its next sibling, taken as the open side panel
- Device settings for sidebar width and side panel share

Provides:
- The target and pull strength of a drag, the landing rectangles and the resistance of a docked view being pulled off

Facts:
- Only an edge dragged outwards counts towards a target

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/SidePanel.tsx`](../SidePanel.tsx.md)
- [`src/frontend/components/ui/center.ts`](../center.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/components/ui/snap-view/Ledge.tsx`](Ledge.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`landingPlaces`](#interface-landingPlaces) | function | ×2 | ×3 | Where a view would land on each target beside the tab in front. | `src/frontend/components/ui/snap-view/magnet.ts:52-66` |
| [`DROP_TARGETS`](#interface-DROP_TARGETS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/magnet.ts:7` |
| [`DropTarget`](#interface-DropTarget) | type | ×1 | ×8 |  | `src/frontend/components/ui/snap-view/magnet.ts:8` |
| [`LANDING`](#interface-LANDING) | constant | ×1 | ×1 | A little past the place and back. No spring: its long tail would hold the content back from its place. | `src/frontend/components/ui/snap-view/magnet.ts:12` |
| [`PULL_SPRING`](#interface-PULL_SPRING) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/magnet.ts:10` |
| [`magnetAt`](#interface-magnetAt) | function | ×1 | ×1 | What the edges do to a dragged window: the target it would land on, and which one pulls at it how strongly (0 to 1). | `src/frontend/components/ui/snap-view/magnet.ts:35-39` |
| [`resistedPull`](#interface-resistedPull) | function | ×1 | ×1 | How far a docked card follows a pull by `dx`, `dy`, null once it pops free. | `src/frontend/components/ui/snap-view/magnet.ts:69-71` |

<a id="interface-landingPlaces"></a>

**`landingPlaces`** · `src/frontend/components/ui/snap-view/magnet.ts:52-66` · function · ×2 files · ×3 uses

```ts
export function landingPlaces(isTool = false): Record<DropTarget, SnapRect>
```

Where a view would land on each target beside the tab in front.

<a id="interface-DROP_TARGETS"></a>

**`DROP_TARGETS`** · `src/frontend/components/ui/snap-view/magnet.ts:7` · constant · ×1 files · ×1 uses

```ts
export const DROP_TARGETS
```

<a id="interface-DropTarget"></a>

**`DropTarget`** · `src/frontend/components/ui/snap-view/magnet.ts:8` · type · ×1 files · ×8 uses

```ts
export type DropTarget
```

<a id="interface-LANDING"></a>

**`LANDING`** · `src/frontend/components/ui/snap-view/magnet.ts:12` · constant · ×1 files · ×1 uses

```ts
export const LANDING
```

A little past the place and back. No spring: its long tail would hold the content back from its place.

<a id="interface-PULL_SPRING"></a>

**`PULL_SPRING`** · `src/frontend/components/ui/snap-view/magnet.ts:10` · constant · ×1 files · ×1 uses

```ts
export const PULL_SPRING
```

<a id="interface-magnetAt"></a>

**`magnetAt`** · `src/frontend/components/ui/snap-view/magnet.ts:35-39` · function · ×1 files · ×1 uses

```ts
export function magnetAt(rect: SnapRect, dx: number, dy: number, hasTab: boolean): { target: DropTarget | null; side: DropTarget; pull: number }
```

What the edges do to a dragged window: the target it would land on, and which one pulls at it how strongly (0 to 1).

<a id="interface-resistedPull"></a>

**`resistedPull`** · `src/frontend/components/ui/snap-view/magnet.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function resistedPull(dx: number, dy: number): { x: number; y: number } | null
```

How far a docked card follows a pull by `dx`, `dy`, null once it pops free.
