# `src/c4/layout.ts`

Saved positions, stored the LikeC4 way: one `.likec4/<viewId>.likec4.snap` per view, holding the whole laid-out view as…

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
