# `src/frontend/features/mobile/files/architectureGeometry.ts`

Geometry of the phone's architecture diagram: fitting it on screen and drawing connections between boxes.

Consumes:
- The desktop's rule for a connection's saved bend, so both pass the same point, though the desktop's routed path around it differs

Provides:
- Connection paths from box border to box border, with the place of their label

Invariants:
- Screen position is diagram position times scale plus the camera offset

Facts:
- The phone never routes connections itself, so the desktop routing library's WebAssembly is not loaded; the module with the bend rule still imports its JavaScript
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
| [`Camera`](#interface-Camera) | interface | ×1 | ×4 | Diagram px to screen px: `screen = diagram * scale + (x, y)`. | `src/frontend/features/mobile/files/architectureGeometry.ts:10` |
| [`MAX_SCALE`](#interface-MAX_SCALE) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/files/architectureGeometry.ts:13` |
| [`MIN_SCALE`](#interface-MIN_SCALE) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/files/architectureGeometry.ts:12` |
| [`Point`](../../../lib/domain/edgeRouting.ts.md#interface-Point) | re-export | ×1 | ×4 | from src/frontend/lib/domain/edgeRouting.ts | `src/frontend/features/mobile/files/architectureGeometry.ts:8` |
| [`clampScale`](#interface-clampScale) | constant | ×1 | ×2 |  | `src/frontend/features/mobile/files/architectureGeometry.ts:17` |
| [`connectionPath`](#interface-connectionPath) | function | ×1 | ×1 | An SVG path from `source`'s border to `target`'s, through the bend point when `bend` is set, and where its label sits. | `src/frontend/features/mobile/files/architectureGeometry.ts:49-57` |
| [`fitCamera`](#interface-fitCamera) | function | ×1 | ×1 | The camera showing every node within a viewport of `width` x `height`, never enlarged past 100%. | `src/frontend/features/mobile/files/architectureGeometry.ts:20-34` |

<a id="interface-Camera"></a>

**`Camera`** · `src/frontend/features/mobile/files/architectureGeometry.ts:10` · interface · ×1 files · ×4 uses

```ts
export interface Camera
```

Diagram px to screen px: `screen = diagram * scale + (x, y)`.

<a id="interface-MAX_SCALE"></a>

**`MAX_SCALE`** · `src/frontend/features/mobile/files/architectureGeometry.ts:13` · constant · ×1 files · ×1 uses

```ts
export const MAX_SCALE
```

<a id="interface-MIN_SCALE"></a>

**`MIN_SCALE`** · `src/frontend/features/mobile/files/architectureGeometry.ts:12` · constant · ×1 files · ×1 uses

```ts
export const MIN_SCALE
```

<a id="interface-Point"></a>

**`Point`** · `src/frontend/features/mobile/files/architectureGeometry.ts:8` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md#interface-Point)

<a id="interface-clampScale"></a>

**`clampScale`** · `src/frontend/features/mobile/files/architectureGeometry.ts:17` · constant · ×1 files · ×2 uses

```ts
export const clampScale
```

<a id="interface-connectionPath"></a>

**`connectionPath`** · `src/frontend/features/mobile/files/architectureGeometry.ts:49-57` · function · ×1 files · ×1 uses

```ts
export function connectionPath(source: Box, target: Box, bend: number | null): { path: string; labelAt: Point }
```

An SVG path from `source`'s border to `target`'s, through the bend point when `bend` is set, and where its label sits.

<a id="interface-fitCamera"></a>

**`fitCamera`** · `src/frontend/features/mobile/files/architectureGeometry.ts:20-34` · function · ×1 files · ×1 uses

```ts
export function fitCamera(nodes: readonly ArchitectureViewNode[], width: number, height: number): Camera
```

The camera showing every node within a viewport of `width` x `height`, never enlarged past 100%.
