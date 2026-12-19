# `ts/visualize/client-lib.ts`

The viewer page's pure logic: state colours, filter, reader HTML, URL fragments and start-page entries.

No DOM access, so tests run without a browser; client.ts wires it to the DOM.

Consumes:
- Types only from ts/index.ts and ts/visualize/types.ts

Provides:
- STATE_ORDER, STATE_COLORS, STATE_LABELS (the one home of state colours)
- matchesFilter, topologySignature, nodeLabel, readerHtml, escapeHtml, withAlpha
- repositoryFragment, repositoryOfFragment, repositoryEntryHtml, summarizeGraph, parseErrorNotice

Invariants:
- Imports only types, so nothing of Node or Bun reaches the browser bundle
- Text reaches HTML only through escapeHtml or the caller's sanitising markdown renderer (note descriptions and overview text)
- repositoryOfFragment and repositoryFragment are inverse; `#/` and unknown fragments mean the start page; an empty fragment means the static copy's openRepository
- The topology signature covers node ids and edges, so a reload keeps the layout when equal

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)

## Imported by

- [`ts/visualize/client.ts`](client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GraphLoad`](#interface-GraphLoad) | type | ×1 | ×1 | Where the load of one repository's graph stands on the start page. | `ts/visualize/client-lib.ts:206-209` |
| [`STATE_COLORS`](#interface-STATE_COLORS) | constant | ×1 | ×2 | One fixed colour per state, shared by the graph, the legend, the index and the reader. | `ts/visualize/client-lib.ts:20-25` |
| [`STATE_LABELS`](#interface-STATE_LABELS) | constant | ×1 | ×3 |  | `ts/visualize/client-lib.ts:27-32` |
| [`STATE_ORDER`](#interface-STATE_ORDER) | constant | ×1 | ×6 | The order of the index's groups and of the filter's toggles: what needs attention first. | `ts/visualize/client-lib.ts:17` |
| [`escapeHtml`](#interface-escapeHtml) | function | ×1 | ×5 | Escape a string for use as HTML text or a quoted attribute value. | `ts/visualize/client-lib.ts:52-54` |
| [`matchesFilter`](#interface-matchesFilter) | function | ×1 | ×1 | Whether a node's path or summary contains the query (case-insensitive) and its state is chosen. | `ts/visualize/client-lib.ts:63-70` |
| [`nodeLabel`](#interface-nodeLabel) | function | ×1 | ×1 | The short name the graph draws beside a node: the last path segment, a directory with its "/". | `ts/visualize/client-lib.ts:80-84` |
| [`parseErrorNotice`](#interface-parseErrorNotice) | function | ×1 | ×1 | The page's notice of files that parsed with errors; null for none, so nothing is shown. | `ts/visualize/client-lib.ts:222-224` |
| [`readerHtml`](#interface-readerHtml) | function | ×1 | ×1 | The reader's HTML of a node; `hasNode` decides whether a path becomes a link that selects its node. | `ts/visualize/client-lib.ts:87-89` |
| [`repositoryEntryHtml`](#interface-repositoryEntryHtml) | function | ×1 | ×2 | A start page entry: an available repository links to its graph, one that is not available shows its last path (`load`… | `ts/visualize/client-lib.ts:251-259` |
| [`repositoryOfFragment`](#interface-repositoryOfFragment) | function | ×1 | ×1 | The repository a fragment shows, null for the start page. | `ts/visualize/client-lib.ts:238-248` |
| [`summarizeGraph`](#interface-summarizeGraph) | function | ×1 | ×1 |  | `ts/visualize/client-lib.ts:214-219` |
| [`topologySignature`](#interface-topologySignature) | function | ×1 | ×1 | The node ids and the edges with their kind; equal signatures let a reload keep the layout. | `ts/visualize/client-lib.ts:73-77` |
| [`MarkdownRenderer`](#interface-MarkdownRenderer) | type | ×0 | ×0 | Markdown to HTML that is safe to insert: the page passes marked followed by DOMPurify.sanitize. | `ts/visualize/client-lib.ts:35` |
| [`NodeFilter`](#interface-NodeFilter) | interface | ×0 | ×0 | The search text and the states whose nodes show. | `ts/visualize/client-lib.ts:38-41` |
| [`RepositorySummary`](#interface-RepositorySummary) | interface | ×0 | ×0 | What the start page shows of an available repository, derived from its graph. | `ts/visualize/client-lib.ts:198-203` |
| [`repositoryFragment`](#interface-repositoryFragment) | function | ×0 | ×0 | The fragment that shows a repository's graph. | `ts/visualize/client-lib.ts:227-229` |
| [`withAlpha`](#interface-withAlpha) | function | ×0 | ×0 | `#RRGGBB` plus an alpha as `rgba(...)`, for the canvas. | `ts/visualize/client-lib.ts:57-60` |

<a id="interface-GraphLoad"></a>

**`GraphLoad`** · `ts/visualize/client-lib.ts:206-209` · type · ×1 files · ×1 uses

```ts
export type GraphLoad
```

Where the load of one repository's graph stands on the start page.

<a id="interface-STATE_COLORS"></a>

**`STATE_COLORS`** · `ts/visualize/client-lib.ts:20-25` · constant · ×1 files · ×2 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

One fixed colour per state, shared by the graph, the legend, the index and the reader.

<a id="interface-STATE_LABELS"></a>

**`STATE_LABELS`** · `ts/visualize/client-lib.ts:27-32` · constant · ×1 files · ×3 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

<a id="interface-STATE_ORDER"></a>

**`STATE_ORDER`** · `ts/visualize/client-lib.ts:17` · constant · ×1 files · ×6 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

The order of the index's groups and of the filter's toggles: what needs attention first.

<a id="interface-escapeHtml"></a>

**`escapeHtml`** · `ts/visualize/client-lib.ts:52-54` · function · ×1 files · ×5 uses

```ts
export function escapeHtml(value: string): string
```

Escape a string for use as HTML text or a quoted attribute value.

<a id="interface-matchesFilter"></a>

**`matchesFilter`** · `ts/visualize/client-lib.ts:63-70` · function · ×1 files · ×1 uses

```ts
export function matchesFilter(node: Pick<MapNode, "path" | "summary" | "state">, filter: NodeFilter): boolean
```

Whether a node's path or summary contains the query (case-insensitive) and its state is chosen.

<a id="interface-nodeLabel"></a>

**`nodeLabel`** · `ts/visualize/client-lib.ts:80-84` · function · ×1 files · ×1 uses

```ts
export function nodeLabel(node: MapNode): string
```

The short name the graph draws beside a node: the last path segment, a directory with its "/".

<a id="interface-parseErrorNotice"></a>

**`parseErrorNotice`** · `ts/visualize/client-lib.ts:222-224` · function · ×1 files · ×1 uses

```ts
export function parseErrorNotice(parseErrorFileCount: number): string | null
```

The page's notice of files that parsed with errors; null for none, so nothing is shown.

<a id="interface-readerHtml"></a>

**`readerHtml`** · `ts/visualize/client-lib.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function readerHtml(node: MapNode, renderMarkdown: MarkdownRenderer, hasNode: (id: string) => boolean): string
```

The reader's HTML of a node; `hasNode` decides whether a path becomes a link that selects its node.

<a id="interface-repositoryEntryHtml"></a>

**`repositoryEntryHtml`** · `ts/visualize/client-lib.ts:251-259` · function · ×1 files · ×2 uses

```ts
export function repositoryEntryHtml(repository: KnownRepository, load: GraphLoad): string
```

A start page entry: an available repository links to its graph, one that is not available shows its last path (`load` unused).

<a id="interface-repositoryOfFragment"></a>

**`repositoryOfFragment`** · `ts/visualize/client-lib.ts:238-248` · function · ×1 files · ×1 uses

```ts
export function repositoryOfFragment(fragment: string, openRepository: string | null = null): string | null
```

The repository a fragment shows, null for the start page.

- `#/<name>`: that name; `#/` or any other fragment: the start page
- No fragment (`location.hash` is ""): `openRepository`, the static copy's choice
- A name that does not decode stays as written, so it fails as an unknown repository

<a id="interface-summarizeGraph"></a>

**`summarizeGraph`** · `ts/visualize/client-lib.ts:214-219` · function · ×1 files · ×1 uses

```ts
export function summarizeGraph(graph: Pick<MapGraph, "nodes">): RepositorySummary
```

<a id="interface-topologySignature"></a>

**`topologySignature`** · `ts/visualize/client-lib.ts:73-77` · function · ×1 files · ×1 uses

```ts
export function topologySignature(graph: Pick<MapGraph, "nodes" | "edges">): string
```

The node ids and the edges with their kind; equal signatures let a reload keep the layout.

<a id="interface-MarkdownRenderer"></a>

**`MarkdownRenderer`** · `ts/visualize/client-lib.ts:35` · type · ×0 files · ×0 uses

```ts
export type MarkdownRenderer
```

Markdown to HTML that is safe to insert: the page passes marked followed by DOMPurify.sanitize.

<a id="interface-NodeFilter"></a>

**`NodeFilter`** · `ts/visualize/client-lib.ts:38-41` · interface · ×0 files · ×0 uses

```ts
export interface NodeFilter
```

The search text and the states whose nodes show.

<a id="interface-RepositorySummary"></a>

**`RepositorySummary`** · `ts/visualize/client-lib.ts:198-203` · interface · ×0 files · ×0 uses

```ts
export interface RepositorySummary
```

What the start page shows of an available repository, derived from its graph.

<a id="interface-repositoryFragment"></a>

**`repositoryFragment`** · `ts/visualize/client-lib.ts:227-229` · function · ×0 files · ×0 uses

```ts
export function repositoryFragment(name: string): string
```

The fragment that shows a repository's graph.

<a id="interface-withAlpha"></a>

**`withAlpha`** · `ts/visualize/client-lib.ts:57-60` · function · ×0 files · ×0 uses

```ts
export function withAlpha(hexColor: string, alpha: number): string
```

`#RRGGBB` plus an alpha as `rgba(...)`, for the canvas.
