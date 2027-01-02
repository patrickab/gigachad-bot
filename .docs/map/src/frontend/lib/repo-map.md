# `src/frontend/lib/repo-map`

?

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`canvas-lib.ts`](repo-map/canvas-lib.ts.md)   | The map canvas's computations, free of DOM: the layout as nested circles, which nodes stand for which at a zoom,… |
| [`canvas.ts`](repo-map/canvas.ts.md)           | The map canvas: draws the repository as nested circles that open while zooming in, with the legend, which filters by… |
| [`dom.ts`](repo-map/dom.ts.md)                 | Small DOM helpers of the explorer page, among them the one place where HTML is inserted into it. |
| [`nodes.ts`](repo-map/nodes.ts.md)             | What the app and the repo-map explorer share of a map's nodes: ids, states and their colours, escaping, an order that… |
| [`palette-lib.ts`](repo-map/palette-lib.ts.md) | Ranks the search index's entries for a query and marks what matched. Every word of the query must match; a match in the… |
| [`sidebar-lib.ts`](repo-map/sidebar-lib.ts.md) | The file tree of a graph and the rows it shows for a set of open directories. |
| [`types.ts`](repo-map/types.ts.md)             | The data shapes of the repo map, which its package owns. Types only: the frontend's bundler cannot load code from… |

## Imports from

- [`packages/memory-store/ts/repo_map/notes/`](../../../packages/memory-store/ts/repo_map/notes.md)
- [`packages/memory-store/ts/repo_map/visualize/`](../../../packages/memory-store/ts/repo_map/visualize.md)
- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/`](../../../packages/memory-store/ts/repo_map/visualize.md)
- [`packages/memory-store/ts/repo_map/visualize/client/`](../../../packages/memory-store/ts/repo_map/visualize/client.md)
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
- [`src/frontend/lib/domain/`](domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`STATE_LABELS`](repo-map/nodes.ts.md#interface-STATE_LABELS) | constant | ×5 | ×8 |  | `src/frontend/lib/repo-map/nodes.ts:37-42` |
| [`$`](repo-map/dom.ts.md#interface-$) | function | ×4 | ×37 | Only for elements that are sure to exist: a missing one is not reported. | `src/frontend/lib/repo-map/dom.ts:4-6` |
| [`ROOT_ID`](repo-map/nodes.ts.md#interface-ROOT_ID) | constant | ×4 | ×6 |  | `src/frontend/lib/repo-map/nodes.ts:6` |
| [`directoryId`](repo-map/nodes.ts.md#interface-directoryId) | function | ×4 | ×14 |  | `src/frontend/lib/repo-map/nodes.ts:8-10` |
| [`escapeHtml`](repo-map/nodes.ts.md#interface-escapeHtml) | function | ×4 | ×31 | Safe as HTML text and as a quoted attribute value. | `src/frontend/lib/repo-map/nodes.ts:53-55` |
| [`insertHtml`](repo-map/dom.ts.md#interface-insertHtml) | function | ×4 | ×19 | The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before. | `src/frontend/lib/repo-map/dom.ts:9-12` |
| [`STATE_COLORS`](repo-map/nodes.ts.md#interface-STATE_COLORS) | constant | ×3 | ×3 |  | `src/frontend/lib/repo-map/nodes.ts:30-35` |
| [`STATE_ORDER`](repo-map/nodes.ts.md#interface-STATE_ORDER) | constant | ×3 | ×5 | What needs attention first. | `src/frontend/lib/repo-map/nodes.ts:28` |
| [`PreparedEntry`](repo-map/palette-lib.ts.md#interface-PreparedEntry) | interface | ×2 | ×4 | An entry with what every query compares, so that it is computed once. | `src/frontend/lib/repo-map/palette-lib.ts:31-41` |
| [`TreeEntry`](repo-map/sidebar-lib.ts.md#interface-TreeEntry) | interface | ×2 | ×2 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` |
| [`ancestorIds`](repo-map/nodes.ts.md#interface-ancestorIds) | function | ×2 | ×3 | The directories above `id`, outermost first; [] for the root. | `src/frontend/lib/repo-map/nodes.ts:21-25` |
| [`buildTree`](repo-map/sidebar-lib.ts.md#interface-buildTree) | function | ×2 | ×2 | Answers the root; throws for a graph without one or with a node whose directory is missing. | `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` |
| [`mountCanvas`](repo-map/canvas.ts.md#interface-mountCanvas) | function | ×2 | ×2 | Draws the map into `region`, which needs a position. Returns what removes it again. | `src/frontend/lib/repo-map/canvas.ts:170-1093` |
| [`prepareSearch`](repo-map/palette-lib.ts.md#interface-prepareSearch) | function | ×2 | ×3 |  | `src/frontend/lib/repo-map/palette-lib.ts:67-69` |
| [`rankEntries`](repo-map/palette-lib.ts.md#interface-rankEntries) | function | ×2 | ×2 | Best first; none for a query without words. | `src/frontend/lib/repo-map/palette-lib.ts:72-82` |
| [`DirectoryPage`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/repo-map/types.ts:4` |
| [`ExplorerEvent`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/repo-map/types.ts:4` |
| [`FileInterface`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `src/frontend/lib/repo-map/types.ts:2` |
| [`FileState`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileState) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `src/frontend/lib/repo-map/types.ts:2` |
| [`MapGraph`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/repo-map/types.ts:4` |
| [`NodePage`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/repo-map/types.ts:4` |
| [`SearchIndex`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchIndex) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/repo-map/types.ts:4` |
| [`SearchResult`](repo-map/palette-lib.ts.md#interface-SearchResult) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/palette-lib.ts:20-28` |
| [`SelectionSource`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/repo-map/types.ts:4` |
| [`TreeRow`](repo-map/sidebar-lib.ts.md#interface-TreeRow) | interface | ×1 | ×5 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` |
| [`parentId`](repo-map/nodes.ts.md#interface-parentId) | function | ×1 | ×1 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `src/frontend/lib/repo-map/nodes.ts:13-18` |
| [`resultRowHtml`](repo-map/palette-lib.ts.md#interface-resultRowHtml) | function | ×1 | ×1 | `state` is null for an id the graph does not hold. | `src/frontend/lib/repo-map/palette-lib.ts:243-257` |
| [`visibleRows`](repo-map/sidebar-lib.ts.md#interface-visibleRows) | function | ×1 | ×1 | The root, then depth-first the children of every open directory. | `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` |

**`STATE_LABELS`** · `src/frontend/lib/repo-map/nodes.ts:37-42` · constant · ×5 files · ×8 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

**`$`** · `src/frontend/lib/repo-map/dom.ts:4-6` · function · ×4 files · ×37 uses

```ts
export function $(selector: string, root: ParentNode = document): HTMLElement
```

Only for elements that are sure to exist: a missing one is not reported.

**`ROOT_ID`** · `src/frontend/lib/repo-map/nodes.ts:6` · constant · ×4 files · ×6 uses

```ts
export const ROOT_ID
```

**`directoryId`** · `src/frontend/lib/repo-map/nodes.ts:8-10` · function · ×4 files · ×14 uses

```ts
export function directoryId(directoryPath: string): string
```

**`escapeHtml`** · `src/frontend/lib/repo-map/nodes.ts:53-55` · function · ×4 files · ×31 uses

```ts
export function escapeHtml(value: string): string
```

Safe as HTML text and as a quoted attribute value.

**`insertHtml`** · `src/frontend/lib/repo-map/dom.ts:9-12` · function · ×4 files · ×19 uses

```ts
export function insertHtml(element: HTMLElement, html: string): void
```

The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before.

**`STATE_COLORS`** · `src/frontend/lib/repo-map/nodes.ts:30-35` · constant · ×3 files · ×3 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

**`STATE_ORDER`** · `src/frontend/lib/repo-map/nodes.ts:28` · constant · ×3 files · ×5 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

What needs attention first.

**`PreparedEntry`** · `src/frontend/lib/repo-map/palette-lib.ts:31-41` · interface · ×2 files · ×4 uses

```ts
export interface PreparedEntry
```

An entry with what every query compares, so that it is computed once.

**`TreeEntry`** · `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` · interface · ×2 files · ×2 uses

```ts
export interface TreeEntry
```

**`ancestorIds`** · `src/frontend/lib/repo-map/nodes.ts:21-25` · function · ×2 files · ×3 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories above `id`, outermost first; [] for the root.

**`buildTree`** · `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` · function · ×2 files · ×2 uses

```ts
export function buildTree(graph: MapGraph): TreeEntry
```

Answers the root; throws for a graph without one or with a node whose directory is missing.

**`mountCanvas`** · `src/frontend/lib/repo-map/canvas.ts:170-1093` · function · ×2 files · ×2 uses

```ts
export function mountCanvas(region: HTMLElement, app: CanvasHost, { hasFitKey = false }: CanvasOptions = {}): () => void
```

Draws the map into `region`, which needs a position. Returns what removes it again.

**`prepareSearch`** · `src/frontend/lib/repo-map/palette-lib.ts:67-69` · function · ×2 files · ×3 uses

```ts
export function prepareSearch(entries: readonly SearchEntry[]): PreparedEntry[]
```

**`rankEntries`** · `src/frontend/lib/repo-map/palette-lib.ts:72-82` · function · ×2 files · ×2 uses

```ts
export function rankEntries(prepared: readonly PreparedEntry[], query: string, limit = Number.POSITIVE_INFINITY): SearchResult[]
```

Best first; none for a query without words.

**`DirectoryPage`** · `src/frontend/lib/repo-map/types.ts:4` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage)

**`ExplorerEvent`** · `src/frontend/lib/repo-map/types.ts:4` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent)

**`FileInterface`** · `src/frontend/lib/repo-map/types.ts:2` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface)

**`FileState`** · `src/frontend/lib/repo-map/types.ts:2` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileState)

**`MapGraph`** · `src/frontend/lib/repo-map/types.ts:4` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph)

**`NodePage`** · `src/frontend/lib/repo-map/types.ts:4` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage)

**`SearchIndex`** · `src/frontend/lib/repo-map/types.ts:4` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchIndex)

**`SearchResult`** · `src/frontend/lib/repo-map/palette-lib.ts:20-28` · interface · ×1 files · ×1 uses

```ts
export interface SearchResult
```

**`SelectionSource`** · `src/frontend/lib/repo-map/types.ts:4` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource)

**`TreeRow`** · `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` · interface · ×1 files · ×5 uses

```ts
export interface TreeRow
```

**`parentId`** · `src/frontend/lib/repo-map/nodes.ts:13-18` · function · ×1 files · ×1 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

**`resultRowHtml`** · `src/frontend/lib/repo-map/palette-lib.ts:243-257` · function · ×1 files · ×1 uses

```ts
export function resultRowHtml(result: SearchResult, state: FileState | null, rowIndex: number, rowId: string): string
```

`state` is null for an id the graph does not hold.

**`visibleRows`** · `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[]
```

The root, then depth-first the children of every open directory.
