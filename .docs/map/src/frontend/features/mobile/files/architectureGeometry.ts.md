# `src/frontend/features/mobile/files/architectureGeometry.ts`

Geometry of the phone's architecture diagram: fitting it on screen and drawing connections between boxes

Consumes:
- The shared rule for a connection's saved bend, so desktop and phone pass the same point, though the desktop's routed path differs

Provides:
- Connection paths from box border to box border, with the place of their label

Invariants:
- Screen position is diagram position times scale plus the camera offset

Facts:
- The phone takes only the geometry helpers `bendPoint` and `centre` from `lib/domain/edgeRouting` and routes no connections, so the libavoid router is not loaded
- Fitting never enlarges a diagram beyond 100%

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](ArchitectureFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Camera`](#interface-Camera) | interface | ×1 | ×4 | Diagram px to screen px: `screen = diagram * scale + (x, y)`. | `src/frontend/features/mobile/files/architectureGeometry.ts:7` |
| [`MAX_SCALE`](#interface-MAX_SCALE) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/files/architectureGeometry.ts:10` |
| [`MIN_SCALE`](#interface-MIN_SCALE) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/files/architectureGeometry.ts:9` |
| [`Point`](../../../lib/domain/edgeBend.ts.md#interface-Point) | re-export | ×1 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/features/mobile/files/architectureGeometry.ts:5` |
| [`clampScale`](#interface-clampScale) | constant | ×1 | ×2 |  | `src/frontend/features/mobile/files/architectureGeometry.ts:14` |
| [`connectionPath`](#interface-connectionPath) | function | ×1 | ×1 | An SVG path from `source`'s border to `target`'s, through the bend point when `bend` is set, and where its label sits. | `src/frontend/features/mobile/files/architectureGeometry.ts:46-54` |
| [`fitCamera`](#interface-fitCamera) | function | ×1 | ×1 | The camera showing every node within `width` x `height`, never enlarged past 100%. | `src/frontend/features/mobile/files/architectureGeometry.ts:17-31` |

<a id="interface-Camera"></a>

**`Camera`** · `src/frontend/features/mobile/files/architectureGeometry.ts:7` · interface · ×1 files · ×4 uses

```ts
export interface Camera
```

Diagram px to screen px: `screen = diagram * scale + (x, y)`.

<a id="interface-MAX_SCALE"></a>

**`MAX_SCALE`** · `src/frontend/features/mobile/files/architectureGeometry.ts:10` · constant · ×1 files · ×1 uses

```ts
export const MAX_SCALE
```

<a id="interface-MIN_SCALE"></a>

**`MIN_SCALE`** · `src/frontend/features/mobile/files/architectureGeometry.ts:9` · constant · ×1 files · ×1 uses

```ts
export const MIN_SCALE
```

<a id="interface-Point"></a>

**`Point`** · `src/frontend/features/mobile/files/architectureGeometry.ts:5` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](../../../lib/domain/edgeBend.ts.md#interface-Point)

<a id="interface-clampScale"></a>

**`clampScale`** · `src/frontend/features/mobile/files/architectureGeometry.ts:14` · constant · ×1 files · ×2 uses

```ts
export const clampScale
```

<a id="interface-connectionPath"></a>

**`connectionPath`** · `src/frontend/features/mobile/files/architectureGeometry.ts:46-54` · function · ×1 files · ×1 uses

```ts
export function connectionPath(source: Box, target: Box, bend: number | null): { path: string; labelAt: Point }
```

An SVG path from `source`'s border to `target`'s, through the bend point when `bend` is set, and where its label sits.

<a id="interface-fitCamera"></a>

**`fitCamera`** · `src/frontend/features/mobile/files/architectureGeometry.ts:17-31` · function · ×1 files · ×1 uses

```ts
export function fitCamera(nodes: readonly ArchitectureViewNode[], width: number, height: number): Camera
```

The camera showing every node within `width` x `height`, never enlarged past 100%.
