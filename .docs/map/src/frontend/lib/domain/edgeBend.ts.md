# `src/frontend/lib/domain/edgeBend.ts`

Geometry of a diagram connection's bend: where a bend passes between two cards, and which bend reaches a point.

Provides:
- The basic point and rectangle types and a rectangle's centre
- The point a bend offset puts off the line between two cards' centres, and the inverse

Invariants:
- It stays a module apart from `edgeRouting.ts` for the routing worker: a worker that imports the module starting it never ends `next build`

Facts:
- A bend is a signed distance from the midpoint along the normal of the line joining the two centres
- Coinciding centres count as length 1, so nothing divides by zero

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/lib/domain/diagramGeometry.ts`](diagramGeometry.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)
- [`src/frontend/lib/domain/libavoidRouting.ts`](libavoidRouting.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](#interface-Point) | interface | ×30 | ×139 |  | `src/frontend/lib/domain/edgeBend.ts:4` |
| [`Rect`](#interface-Rect) | interface | ×11 | ×39 |  | `src/frontend/lib/domain/edgeBend.ts:6-9` |
| [`centre`](#interface-centre) | constant | ×6 | ×14 |  | `src/frontend/lib/domain/edgeBend.ts:11` |
| [`bendPoint`](#interface-bendPoint) | constant | ×4 | ×3 | Where a connection with this bend passes. | `src/frontend/lib/domain/edgeBend.ts:26` |
| [`bendThrough`](#interface-bendThrough) | constant | ×2 | ×3 | The bend that makes a connection pass level with `point`. | `src/frontend/lib/domain/edgeBend.ts:29` |
| [`normalOffset`](#interface-normalOffset) | function | ×1 | ×0 | The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse. | `src/frontend/lib/domain/edgeBend.ts:20-23` |
| [`normalPoint`](#interface-normalPoint) | function | ×1 | ×0 | The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them. | `src/frontend/lib/domain/edgeBend.ts:14-17` |

<a id="interface-Point"></a>

**`Point`** · `src/frontend/lib/domain/edgeBend.ts:4` · interface · ×30 files · ×139 uses

```ts
export interface Point
```

<a id="interface-Rect"></a>

**`Rect`** · `src/frontend/lib/domain/edgeBend.ts:6-9` · interface · ×11 files · ×39 uses

```ts
export interface Rect extends Point
```

<a id="interface-centre"></a>

**`centre`** · `src/frontend/lib/domain/edgeBend.ts:11` · constant · ×6 files · ×14 uses

```ts
export const centre
```

<a id="interface-bendPoint"></a>

**`bendPoint`** · `src/frontend/lib/domain/edgeBend.ts:26` · constant · ×4 files · ×3 uses

```ts
export const bendPoint
```

Where a connection with this bend passes.

<a id="interface-bendThrough"></a>

**`bendThrough`** · `src/frontend/lib/domain/edgeBend.ts:29` · constant · ×2 files · ×3 uses

```ts
export const bendThrough
```

The bend that makes a connection pass level with `point`.

<a id="interface-normalOffset"></a>

**`normalOffset`** · `src/frontend/lib/domain/edgeBend.ts:20-23` · function · ×1 files · ×0 uses

```ts
export function normalOffset(a: Point, b: Point, point: Point): number
```

The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse.

<a id="interface-normalPoint"></a>

**`normalPoint`** · `src/frontend/lib/domain/edgeBend.ts:14-17` · function · ×1 files · ×0 uses

```ts
export function normalPoint(a: Point, b: Point, offset: number): Point
```

The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them.
