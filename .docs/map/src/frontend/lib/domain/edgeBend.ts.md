# `src/frontend/lib/domain/edgeBend.ts`

Where a connection's saved bend lies between its two cards, and the reverse; edgeRouting.ts passes all of it on to the…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)
- [`src/frontend/lib/domain/edgeRoutingWorker.ts`](edgeRoutingWorker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](#interface-Point) | interface | ×23 | ×108 |  | `src/frontend/lib/domain/edgeBend.ts:5` |
| [`Rect`](#interface-Rect) | interface | ×7 | ×30 |  | `src/frontend/lib/domain/edgeBend.ts:7-10` |
| [`centre`](#interface-centre) | constant | ×5 | ×10 |  | `src/frontend/lib/domain/edgeBend.ts:12` |
| [`bendPoint`](#interface-bendPoint) | constant | ×4 | ×3 | Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line… | `src/frontend/lib/domain/edgeBend.ts:27` |
| [`bendThrough`](#interface-bendThrough) | constant | ×2 | ×3 | The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`. | `src/frontend/lib/domain/edgeBend.ts:30` |
| [`normalOffset`](#interface-normalOffset) | function | ×1 | ×0 | The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse. | `src/frontend/lib/domain/edgeBend.ts:21-24` |
| [`normalPoint`](#interface-normalPoint) | function | ×1 | ×0 | The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them. | `src/frontend/lib/domain/edgeBend.ts:15-18` |

<a id="interface-Point"></a>

**`Point`** · `src/frontend/lib/domain/edgeBend.ts:5` · interface · ×23 files · ×108 uses

```ts
export interface Point
```

<a id="interface-Rect"></a>

**`Rect`** · `src/frontend/lib/domain/edgeBend.ts:7-10` · interface · ×7 files · ×30 uses

```ts
export interface Rect extends Point
```

<a id="interface-centre"></a>

**`centre`** · `src/frontend/lib/domain/edgeBend.ts:12` · constant · ×5 files · ×10 uses

```ts
export const centre
```

<a id="interface-bendPoint"></a>

**`bendPoint`** · `src/frontend/lib/domain/edgeBend.ts:27` · constant · ×4 files · ×3 uses

```ts
export const bendPoint
```

Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line joining them.

<a id="interface-bendThrough"></a>

**`bendThrough`** · `src/frontend/lib/domain/edgeBend.ts:30` · constant · ×2 files · ×3 uses

```ts
export const bendThrough
```

The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`.

<a id="interface-normalOffset"></a>

**`normalOffset`** · `src/frontend/lib/domain/edgeBend.ts:21-24` · function · ×1 files · ×0 uses

```ts
export function normalOffset(a: Point, b: Point, point: Point): number
```

The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse.

<a id="interface-normalPoint"></a>

**`normalPoint`** · `src/frontend/lib/domain/edgeBend.ts:15-18` · function · ×1 files · ×0 uses

```ts
export function normalPoint(a: Point, b: Point, offset: number): Point
```

The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them.
