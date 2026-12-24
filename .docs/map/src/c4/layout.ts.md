# `src/c4/layout.ts`

Reads and writes hand-arranged diagram positions and merges them over LikeC4's automatic layout.

When a user arranges a view by hand, the positions are kept in LikeC4's own snapshot format, one file per view. This module reduces a snapshot to pins (a rectangle per node, a bend per connection) and applies them to a fresh automatic layout, so arranged nodes stay put and elements added since go beside them.

Consumes:
- Snapshot files `.likec4/<viewId>.likec4.snap`, JSON5 text holding a whole laid-out view
- LikeC4's laid-out view, as the base that pins are applied to

Provides:
- A laid-out view in which pinned nodes keep their place, ready to draw or to store as a snapshot
- Snapshot text formatted as LikeC4 writes it
- The stable connection key `source->target` used by pins and the UI payload

Invariants:
- A pin wins over moves inherited from a parent and over the block move of new elements
- A compound node only ever grows to contain its children, even when it is pinned
- Parents are moved before children, compounds are grown innermost first

Facts:
- A snapshot with a single malformed node or edge is ignored as a whole and its view falls back to automatic layout
- All connections from one source to the same target share one bend, because the key holds only the two ends
- The bend is the offset of the point the curve passes through; the quadratic control point sits twice as far out
- A straight connection between two unmoved nodes keeps LikeC4's own route; any other is redrawn as one curve
- New elements only move aside as a block when their top-level ancestor is unpinned, then even out of a pinned parent below it; under a pinned top-level ancestor they follow their parent

## Directory

- [`src/c4/`](../c4.md)

## Imported by

- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/operation.ts`](ops/operation.ts.md)
- [`src/c4/ops/pins.ts`](ops/pins.ts.md)
- [`src/c4/payload.ts`](payload.ts.md)
- [`src/c4/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Pins`](#interface-Pins) | type | ×4 | ×9 | Per view id; a view without an entry is auto-laid-out and has no snapshot. | `src/c4/layout.ts:31` |
| [`Snapshots`](#interface-Snapshots) | type | ×3 | ×5 | Snapshot files by workspace-relative path, e.g. `.likec4/index.likec4.snap`. | `src/c4/layout.ts:34` |
| [`ViewPins`](#interface-ViewPins) | interface | ×2 | ×2 |  | `src/c4/layout.ts:24-28` |
| [`edgeKey`](#interface-edgeKey) | constant | ×2 | ×2 |  | `src/c4/layout.ts:41` |
| [`NodePin`](#interface-NodePin) | interface | ×1 | ×2 | A saved node position; a size left out keeps LikeC4's. | `src/c4/layout.ts:17-22` |
| [`pinView`](#interface-pinView) | function | ×1 | ×1 | LikeC4's auto-layout with `pins` applied, step by step: | `src/c4/layout.ts:155-218` |
| [`readPins`](#interface-readPins) | function | ×1 | ×2 | The pins the snapshot files hold. A file that does not parse, or has any node or edge without string ids and finite… | `src/c4/layout.ts:91-117` |
| [`snapshotPath`](#interface-snapshotPath) | constant | ×1 | ×1 |  | `src/c4/layout.ts:39` |
| [`snapshotText`](#interface-snapshotText) | constant | ×1 | ×1 | The snapshot file text, formatted as LikeC4 writes it. | `src/c4/layout.ts:221` |
| [`splitEdgeKey`](#interface-splitEdgeKey) | constant | ×1 | ×1 | The inverse of `edgeKey`. | `src/c4/layout.ts:44-47` |
| [`NodeRect`](#interface-NodeRect) | interface | ×0 | ×0 |  | `src/c4/layout.ts:9-14` |

<a id="interface-Pins"></a>

**`Pins`** · `src/c4/layout.ts:31` · type · ×4 files · ×9 uses

```ts
export type Pins
```

Per view id; a view without an entry is auto-laid-out and has no snapshot.

<a id="interface-Snapshots"></a>

**`Snapshots`** · `src/c4/layout.ts:34` · type · ×3 files · ×5 uses

```ts
export type Snapshots
```

Snapshot files by workspace-relative path, e.g. `.likec4/index.likec4.snap`.

<a id="interface-ViewPins"></a>

**`ViewPins`** · `src/c4/layout.ts:24-28` · interface · ×2 files · ×2 uses

```ts
export interface ViewPins
```

<a id="interface-edgeKey"></a>

**`edgeKey`** · `src/c4/layout.ts:41` · constant · ×2 files · ×2 uses

```ts
export const edgeKey
```

<a id="interface-NodePin"></a>

**`NodePin`** · `src/c4/layout.ts:17-22` · interface · ×1 files · ×2 uses

```ts
export interface NodePin
```

A saved node position; a size left out keeps LikeC4's.

<a id="interface-pinView"></a>

**`pinView`** · `src/c4/layout.ts:155-218` · function · ×1 files · ×1 uses

```ts
export function pinView(view: LayoutedElementView, pins: ViewPins | undefined): LayoutedElementView
```

LikeC4's auto-layout with `pins` applied, step by step:
- a pinned node takes its pin, and a pinned bend reshapes its connection;
- an unpinned descendant moves by as much as its parent did, keeping its place inside it;
- unpinned top-level groups, i.e. elements added since the view was arranged, move as
  one block beside the arranged graph;
- a compound grows to contain its children and never shrinks.
A pin wins over the inherited and block moves; only the growth can still widen a
pinned compound. A connection without a bend between two unmoved nodes keeps LikeC4's route.

<a id="interface-readPins"></a>

**`readPins`** · `src/c4/layout.ts:91-117` · function · ×1 files · ×2 uses

```ts
export function readPins(snapshots: Snapshots): Pins
```

The pins the snapshot files hold. A file that does not parse, or has any node or
edge without string ids and finite coordinates, is ignored as a whole, so its view
is auto-laid-out.

<a id="interface-snapshotPath"></a>

**`snapshotPath`** · `src/c4/layout.ts:39` · constant · ×1 files · ×1 uses

```ts
export const snapshotPath
```

<a id="interface-snapshotText"></a>

**`snapshotText`** · `src/c4/layout.ts:221` · constant · ×1 files · ×1 uses

```ts
export const snapshotText
```

The snapshot file text, formatted as LikeC4 writes it.

<a id="interface-splitEdgeKey"></a>

**`splitEdgeKey`** · `src/c4/layout.ts:44-47` · constant · ×1 files · ×1 uses

```ts
export const splitEdgeKey
```

The inverse of `edgeKey`.

<a id="interface-NodeRect"></a>

**`NodeRect`** · `src/c4/layout.ts:9-14` · interface · ×0 files · ×0 uses

```ts
export interface NodeRect
```
