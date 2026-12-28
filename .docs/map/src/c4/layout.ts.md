# `src/c4/layout.ts`

Reads and writes hand-arranged diagram positions and merges them over LikeC4's automatic layout.

When a user arranges a view by hand, the positions are kept in LikeC4's own snapshot format, one file per view. This module reduces a snapshot to pins (a rectangle per node, a bend per connection) and applies them to a fresh automatic layout, so arranged nodes stay put and elements added since go beside them.

Consumes:
- Snapshot files `.likec4/<viewId>.likec4.snap`, JSON5 text holding a whole laid-out view
- LikeC4's laid-out view, as the base that pins are applied to

Provides:
- The pins the snapshot files hold, per view id, and the list of files that cannot be used, each with a reason for the user
- A laid-out view in which pinned nodes keep their place, ready to draw or to store as a snapshot
- Snapshot text formatted as LikeC4 writes it
- The stable connection key `source->target` used by pins and the UI payload

Invariants:
- A pin wins over moves inherited from a parent and over the block move of new elements
- A compound node only ever grows to contain its children, even when it is pinned
- Parents are moved before children, compounds are grown innermost first

Facts:
- A snapshot that does not parse, or has a single malformed node or edge, is rejected as a whole: its view falls back to automatic layout and the file is listed as unreadable
- All connections from one source to the same target share one bend, because the key holds only the two ends
- The bend is the offset of the point the curve passes through; the quadratic control point sits twice as far out
- A straight connection between two unmoved nodes keeps LikeC4's own route; any other is redrawn as one curve
- New elements only move aside as a block when their top-level ancestor is unpinned, then even out of a pinned parent below it; under a pinned top-level ancestor they follow their parent

## Directory

- [`src/c4/`](../c4.md)

## Imported by

- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/context.ts`](ops/context.ts.md)
- [`src/c4/ops/operation.ts`](ops/operation.ts.md)
- [`src/c4/ops/pins.ts`](ops/pins.ts.md)
- [`src/c4/payload.ts`](payload.ts.md)
- [`src/c4/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Snapshots`](#interface-Snapshots) | type | ×3 | ×6 | Snapshot files by workspace-relative path, e.g. `.likec4/index.likec4.snap`. | `src/c4/layout.ts:31` |
| [`Pins`](#interface-Pins) | type | ×2 | ×6 | Per view id; a view without an entry is auto-laid-out and has no snapshot. | `src/c4/layout.ts:28` |
| [`SavedLayouts`](#interface-SavedLayouts) | interface | ×2 | ×3 |  | `src/c4/layout.ts:40-45` |
| [`UnreadableLayout`](#interface-UnreadableLayout) | interface | ×2 | ×4 | A layout file whose positions cannot be used; `reason` is shown to the user. | `src/c4/layout.ts:34-38` |
| [`ViewPins`](#interface-ViewPins) | interface | ×2 | ×2 |  | `src/c4/layout.ts:21-25` |
| [`edgeKey`](#interface-edgeKey) | constant | ×2 | ×2 |  | `src/c4/layout.ts:56` |
| [`NodePin`](#interface-NodePin) | interface | ×1 | ×2 | A saved node position; a size left out keeps LikeC4's. | `src/c4/layout.ts:14-19` |
| [`pinView`](#interface-pinView) | function | ×1 | ×1 | LikeC4's auto-layout of `view` with its saved positions applied. | `src/c4/layout.ts:240-250` |
| [`readLayouts`](#interface-readLayouts) | function | ×1 | ×2 | Reads the snapshot files. One that cannot be used has no pins, so its view is auto-laid-out, and is listed as… | `src/c4/layout.ts:123-136` |
| [`snapshotPath`](#interface-snapshotPath) | constant | ×1 | ×1 |  | `src/c4/layout.ts:50` |
| [`snapshotText`](#interface-snapshotText) | constant | ×1 | ×1 | Formatted as LikeC4 writes its snapshot files. | `src/c4/layout.ts:253` |
| [`snapshotView`](#interface-snapshotView) | constant | ×1 | ×1 | The inverse of `snapshotPath`; null for any other file. | `src/c4/layout.ts:53-54` |
| [`splitEdgeKey`](#interface-splitEdgeKey) | constant | ×1 | ×1 |  | `src/c4/layout.ts:58-61` |
| [`COMPOUND_PADDING`](#interface-COMPOUND_PADDING) | constant | ×0 | ×0 | Space between a compound's border and its outermost children. | `src/c4/layout.ts:158` |
| [`COMPOUND_TITLE`](#interface-COMPOUND_TITLE) | constant | ×0 | ×0 | Room above the first child for the compound's own title. | `src/c4/layout.ts:160` |
| [`NodeRect`](#interface-NodeRect) | interface | ×0 | ×0 |  | `src/c4/layout.ts:6-11` |

<a id="interface-Snapshots"></a>

**`Snapshots`** · `src/c4/layout.ts:31` · type · ×3 files · ×6 uses

```ts
export type Snapshots
```

Snapshot files by workspace-relative path, e.g. `.likec4/index.likec4.snap`.

<a id="interface-Pins"></a>

**`Pins`** · `src/c4/layout.ts:28` · type · ×2 files · ×6 uses

```ts
export type Pins
```

Per view id; a view without an entry is auto-laid-out and has no snapshot.

<a id="interface-SavedLayouts"></a>

**`SavedLayouts`** · `src/c4/layout.ts:40-45` · interface · ×2 files · ×3 uses

```ts
export interface SavedLayouts
```

<a id="interface-UnreadableLayout"></a>

**`UnreadableLayout`** · `src/c4/layout.ts:34-38` · interface · ×2 files · ×4 uses

```ts
export interface UnreadableLayout
```

A layout file whose positions cannot be used; `reason` is shown to the user.

<a id="interface-ViewPins"></a>

**`ViewPins`** · `src/c4/layout.ts:21-25` · interface · ×2 files · ×2 uses

```ts
export interface ViewPins
```

<a id="interface-edgeKey"></a>

**`edgeKey`** · `src/c4/layout.ts:56` · constant · ×2 files · ×2 uses

```ts
export const edgeKey
```

<a id="interface-NodePin"></a>

**`NodePin`** · `src/c4/layout.ts:14-19` · interface · ×1 files · ×2 uses

```ts
export interface NodePin
```

A saved node position; a size left out keeps LikeC4's.

<a id="interface-pinView"></a>

**`pinView`** · `src/c4/layout.ts:240-250` · function · ×1 files · ×1 uses

```ts
export function pinView(view: LayoutedElementView, pins: ViewPins | undefined): LayoutedElementView
```

LikeC4's auto-layout of `view` with its saved positions applied.

<a id="interface-readLayouts"></a>

**`readLayouts`** · `src/c4/layout.ts:123-136` · function · ×1 files · ×2 uses

```ts
export function readLayouts(files: Snapshots): SavedLayouts
```

Reads the snapshot files. One that cannot be used has no pins, so its view is auto-laid-out, and is listed as unreadable.

<a id="interface-snapshotPath"></a>

**`snapshotPath`** · `src/c4/layout.ts:50` · constant · ×1 files · ×1 uses

```ts
export const snapshotPath
```

<a id="interface-snapshotText"></a>

**`snapshotText`** · `src/c4/layout.ts:253` · constant · ×1 files · ×1 uses

```ts
export const snapshotText
```

Formatted as LikeC4 writes its snapshot files.

<a id="interface-snapshotView"></a>

**`snapshotView`** · `src/c4/layout.ts:53-54` · constant · ×1 files · ×1 uses

```ts
export const snapshotView
```

The inverse of `snapshotPath`; null for any other file.

<a id="interface-splitEdgeKey"></a>

**`splitEdgeKey`** · `src/c4/layout.ts:58-61` · constant · ×1 files · ×1 uses

```ts
export const splitEdgeKey
```

<a id="interface-COMPOUND_PADDING"></a>

**`COMPOUND_PADDING`** · `src/c4/layout.ts:158` · constant · ×0 files · ×0 uses

```ts
export const COMPOUND_PADDING
```

Space between a compound's border and its outermost children.

<a id="interface-COMPOUND_TITLE"></a>

**`COMPOUND_TITLE`** · `src/c4/layout.ts:160` · constant · ×0 files · ×0 uses

```ts
export const COMPOUND_TITLE
```

Room above the first child for the compound's own title.

<a id="interface-NodeRect"></a>

**`NodeRect`** · `src/c4/layout.ts:6-11` · interface · ×0 files · ×0 uses

```ts
export interface NodeRect
```
