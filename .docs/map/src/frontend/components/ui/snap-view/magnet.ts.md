# `src/frontend/components/ui/snap-view/magnet.ts`

Where a dragged view lands and how it is drawn there: near an edge its frame stretches towards it, let go it springs…

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/SidePanel.tsx`](../SidePanel.tsx.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DropTarget`](#interface-DropTarget) | type | ×2 | ×9 |  | `src/frontend/components/ui/snap-view/magnet.ts:8` |
| [`landingPlaces`](#interface-landingPlaces) | function | ×2 | ×3 | Where a view would land on each target, measured from the tab in front: the cards of the sidebar and the side panel,… | `src/frontend/components/ui/snap-view/magnet.ts:41-55` |
| [`DROP_TARGETS`](#interface-DROP_TARGETS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/magnet.ts:7` |
| [`LAND_SPRING`](#interface-LAND_SPRING) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/magnet.ts:11` |
| [`PULL_SPRING`](#interface-PULL_SPRING) | constant | ×1 | ×2 |  | `src/frontend/components/ui/snap-view/magnet.ts:10` |
| [`magnetAt`](#interface-magnetAt) | function | ×1 | ×1 | What the edges do to a dragged window: the target it would land on, and which one pulls at it how strongly (0 to 1). | `src/frontend/components/ui/snap-view/magnet.ts:34-38` |
| [`resistedPull`](#interface-resistedPull) | function | ×1 | ×1 | How far a docked card follows a pull by `dx`, `dy`, null once it pops free. | `src/frontend/components/ui/snap-view/magnet.ts:58-60` |

<a id="interface-DropTarget"></a>

**`DropTarget`** · `src/frontend/components/ui/snap-view/magnet.ts:8` · type · ×2 files · ×9 uses

```ts
export type DropTarget
```

<a id="interface-landingPlaces"></a>

**`landingPlaces`** · `src/frontend/components/ui/snap-view/magnet.ts:41-55` · function · ×2 files · ×3 uses

```ts
export function landingPlaces(): Record<DropTarget, SnapRect>
```

Where a view would land on each target, measured from the tab in front: the cards of the sidebar and the side panel, and the room of a tab beside the sidebar.

<a id="interface-DROP_TARGETS"></a>

**`DROP_TARGETS`** · `src/frontend/components/ui/snap-view/magnet.ts:7` · constant · ×1 files · ×1 uses

```ts
export const DROP_TARGETS
```

<a id="interface-LAND_SPRING"></a>

**`LAND_SPRING`** · `src/frontend/components/ui/snap-view/magnet.ts:11` · constant · ×1 files · ×1 uses

```ts
export const LAND_SPRING
```

<a id="interface-PULL_SPRING"></a>

**`PULL_SPRING`** · `src/frontend/components/ui/snap-view/magnet.ts:10` · constant · ×1 files · ×2 uses

```ts
export const PULL_SPRING
```

<a id="interface-magnetAt"></a>

**`magnetAt`** · `src/frontend/components/ui/snap-view/magnet.ts:34-38` · function · ×1 files · ×1 uses

```ts
export function magnetAt(rect: SnapRect, dx: number, dy: number, hasTab: boolean): { target: DropTarget | null; side: DropTarget; pull: number }
```

What the edges do to a dragged window: the target it would land on, and which one pulls at it how strongly (0 to 1).

<a id="interface-resistedPull"></a>

**`resistedPull`** · `src/frontend/components/ui/snap-view/magnet.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function resistedPull(dx: number, dy: number): { x: number; y: number } | null
```

How far a docked card follows a pull by `dx`, `dy`, null once it pops free.
