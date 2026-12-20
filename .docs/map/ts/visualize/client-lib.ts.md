# `ts/visualize/client-lib.ts`

Pure helpers shared by the viewer's browser modules: node id rule, escaping, state colours, URL fragment, start page.

Holds only what several browser modules use; a pure function of a single panel lives in that panel's client/*-lib.ts. No DOM access, so tests run without a browser.

Consumes:
- Types only from ts/index.ts and ts/visualize/types.ts

Provides:
- ROOT_ID, parentId, ancestorIds: the one home of the graph's parent-directory id rule, used by canvas, sidebar and wiki
- STATE_ORDER, STATE_COLORS, STATE_LABELS (the one home of state colours)
- escapeHtml
- fragmentOf/parseFragment codec of repository and selected node id; repositoryFragment, repositoryOfFragment
- documentTitle: `<selection> · <repository> · repo-map`, `<repository> · repo-map` or `repo-map`
- repositoryEntryHtml, summarizeGraph, parseErrorNotice for the start view and status pills

Invariants:
- Node ids: a file's id is its path, a directory's its path plus `/`, the root `/`; parentId is `/` at the top level, else `<dir>/`, and also accepts a path without trailing slash
- Imports only types, so nothing of Node or Bun reaches the browser bundle
- Fragment: `#/<encodeURIComponent(repository)>` then optionally `/` and the node id with each `/`-segment encoded (root id `/` gives `#/<repo>//`); fragmentOf and parseFragment are inverse
- `#/` and fragments without the `#/` prefix mean the start view; an empty fragment means the static copy's openRepository; an undecodable part stays as written
- Text reaches HTML only through escapeHtml

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)

## Imported by

- [`ts/visualize/client.ts`](client.ts.md)
- [`ts/visualize/client/app.ts`](client/app.ts.md)
- [`ts/visualize/client/canvas-lib.ts`](client/canvas-lib.ts.md)
- [`ts/visualize/client/canvas.ts`](client/canvas.ts.md)
- [`ts/visualize/client/palette-lib.ts`](client/palette-lib.ts.md)
- [`ts/visualize/client/sidebar-lib.ts`](client/sidebar-lib.ts.md)
- [`ts/visualize/client/sidebar.ts`](client/sidebar.ts.md)
- [`ts/visualize/client/wiki-lib.ts`](client/wiki-lib.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`escapeHtml`](#interface-escapeHtml) | function | ×4 | ×30 | Escape a string for use as HTML text or a quoted attribute value. | `ts/visualize/client-lib.ts:61-63` |
| [`parentId`](#interface-parentId) | function | ×4 | ×4 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `ts/visualize/client-lib.ts:20-25` |
| [`ROOT_ID`](#interface-ROOT_ID) | constant | ×3 | ×7 | The id of the root directory node. | `ts/visualize/client-lib.ts:17` |
| [`STATE_LABELS`](#interface-STATE_LABELS) | constant | ×3 | ×5 |  | `ts/visualize/client-lib.ts:45-50` |
| [`ancestorIds`](#interface-ancestorIds) | function | ×3 | ×3 | The directories that must be open for the row of `id` to show, outermost first; [] for the root. | `ts/visualize/client-lib.ts:28-32` |
| [`STATE_COLORS`](#interface-STATE_COLORS) | constant | ×2 | ×5 | One fixed colour per state, shared by every panel and the start page. | `ts/visualize/client-lib.ts:38-43` |
| [`STATE_ORDER`](#interface-STATE_ORDER) | constant | ×2 | ×5 | The order of the canvas legend and of the start page's counts: what needs attention first. | `ts/visualize/client-lib.ts:35` |
| [`FragmentTarget`](#interface-FragmentTarget) | interface | ×1 | ×3 | What the URL fragment names: a repository (null: the start view) and a selected node id within it. | `ts/visualize/client-lib.ts:68-71` |
| [`GraphLoad`](#interface-GraphLoad) | type | ×1 | ×1 | Where the load of one repository's graph stands on the start page. | `ts/visualize/client-lib.ts:143-146` |
| [`documentTitle`](#interface-documentTitle) | function | ×1 | ×2 | `&lt;selection> · &lt;repository> · repo-map`, `&lt;repository> · repo-map` or `repo-map`; the selection is the node id. | `ts/visualize/client-lib.ts:126-130` |
| [`fragmentOf`](#interface-fragmentOf) | function | ×1 | ×1 | The fragment that names `target`; a selection without repository is dropped. | `ts/visualize/client-lib.ts:79-85` |
| [`parseErrorNotice`](#interface-parseErrorNotice) | function | ×1 | ×1 | The page's notice of files that parsed with errors; null for none, so nothing is shown. | `ts/visualize/client-lib.ts:158-161` |
| [`parseFragment`](#interface-parseFragment) | function | ×1 | ×2 | What a fragment names. | `ts/visualize/client-lib.ts:94-105` |
| [`repositoryEntryHtml`](#interface-repositoryEntryHtml) | function | ×1 | ×2 | A start page entry: an available repository links to its graph, one that is not available shows its last path (`load`… | `ts/visualize/client-lib.ts:164-172` |
| [`summarizeGraph`](#interface-summarizeGraph) | function | ×1 | ×1 |  | `ts/visualize/client-lib.ts:150-155` |
| [`RepositorySummary`](#interface-RepositorySummary) | interface | ×0 | ×0 | What the start page shows of an available repository, derived from its graph. | `ts/visualize/client-lib.ts:135-140` |
| [`repositoryFragment`](#interface-repositoryFragment) | function | ×0 | ×0 | The fragment that shows a repository's graph without selection. | `ts/visualize/client-lib.ts:116-118` |
| [`repositoryOfFragment`](#interface-repositoryOfFragment) | function | ×0 | ×0 | The repository a fragment shows, null for the start page (rules of `parseFragment`). | `ts/visualize/client-lib.ts:121-123` |

<a id="interface-escapeHtml"></a>

**`escapeHtml`** · `ts/visualize/client-lib.ts:61-63` · function · ×4 files · ×30 uses

```ts
export function escapeHtml(value: string): string
```

Escape a string for use as HTML text or a quoted attribute value.

<a id="interface-parentId"></a>

**`parentId`** · `ts/visualize/client-lib.ts:20-25` · function · ×4 files · ×4 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

<a id="interface-ROOT_ID"></a>

**`ROOT_ID`** · `ts/visualize/client-lib.ts:17` · constant · ×3 files · ×7 uses

```ts
export const ROOT_ID
```

The id of the root directory node.

<a id="interface-STATE_LABELS"></a>

**`STATE_LABELS`** · `ts/visualize/client-lib.ts:45-50` · constant · ×3 files · ×5 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

<a id="interface-ancestorIds"></a>

**`ancestorIds`** · `ts/visualize/client-lib.ts:28-32` · function · ×3 files · ×3 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories that must be open for the row of `id` to show, outermost first; [] for the root.

<a id="interface-STATE_COLORS"></a>

**`STATE_COLORS`** · `ts/visualize/client-lib.ts:38-43` · constant · ×2 files · ×5 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

One fixed colour per state, shared by every panel and the start page.

<a id="interface-STATE_ORDER"></a>

**`STATE_ORDER`** · `ts/visualize/client-lib.ts:35` · constant · ×2 files · ×5 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

The order of the canvas legend and of the start page's counts: what needs attention first.

<a id="interface-FragmentTarget"></a>

**`FragmentTarget`** · `ts/visualize/client-lib.ts:68-71` · interface · ×1 files · ×3 uses

```ts
export interface FragmentTarget
```

What the URL fragment names: a repository (null: the start view) and a selected node id within it.

<a id="interface-GraphLoad"></a>

**`GraphLoad`** · `ts/visualize/client-lib.ts:143-146` · type · ×1 files · ×1 uses

```ts
export type GraphLoad
```

Where the load of one repository's graph stands on the start page.

<a id="interface-documentTitle"></a>

**`documentTitle`** · `ts/visualize/client-lib.ts:126-130` · function · ×1 files · ×2 uses

```ts
export function documentTitle(target: FragmentTarget): string
```

`<selection> · <repository> · repo-map`, `<repository> · repo-map` or `repo-map`; the selection is the node id.

<a id="interface-fragmentOf"></a>

**`fragmentOf`** · `ts/visualize/client-lib.ts:79-85` · function · ×1 files · ×1 uses

```ts
export function fragmentOf(target: FragmentTarget): string
```

The fragment that names `target`; a selection without repository is dropped.

<a id="interface-parseErrorNotice"></a>

**`parseErrorNotice`** · `ts/visualize/client-lib.ts:158-161` · function · ×1 files · ×1 uses

```ts
export function parseErrorNotice(parseErrorFileCount: number): string | null
```

The page's notice of files that parsed with errors; null for none, so nothing is shown.

<a id="interface-parseFragment"></a>

**`parseFragment`** · `ts/visualize/client-lib.ts:94-105` · function · ×1 files · ×2 uses

```ts
export function parseFragment(fragment: string, openRepository: string | null = null): FragmentTarget
```

What a fragment names.

- No fragment (`location.hash` is ""): `openRepository`, the static copy's choice, without selection
- `#/` or a fragment without the `#/` prefix: the start view
- A part that does not decode stays as written, so it fails as an unknown repository or node

<a id="interface-repositoryEntryHtml"></a>

**`repositoryEntryHtml`** · `ts/visualize/client-lib.ts:164-172` · function · ×1 files · ×2 uses

```ts
export function repositoryEntryHtml(repository: KnownRepository, load: GraphLoad): string
```

A start page entry: an available repository links to its graph, one that is not available shows its last path (`load` unused).

<a id="interface-summarizeGraph"></a>

**`summarizeGraph`** · `ts/visualize/client-lib.ts:150-155` · function · ×1 files · ×1 uses

```ts
export function summarizeGraph(graph: Pick<MapGraph, "nodes">): RepositorySummary
```

<a id="interface-RepositorySummary"></a>

**`RepositorySummary`** · `ts/visualize/client-lib.ts:135-140` · interface · ×0 files · ×0 uses

```ts
export interface RepositorySummary
```

What the start page shows of an available repository, derived from its graph.

<a id="interface-repositoryFragment"></a>

**`repositoryFragment`** · `ts/visualize/client-lib.ts:116-118` · function · ×0 files · ×0 uses

```ts
export function repositoryFragment(name: string): string
```

The fragment that shows a repository's graph without selection.

<a id="interface-repositoryOfFragment"></a>

**`repositoryOfFragment`** · `ts/visualize/client-lib.ts:121-123` · function · ×0 files · ×0 uses

```ts
export function repositoryOfFragment(fragment: string, openRepository: string | null = null): string | null
```

The repository a fragment shows, null for the start page (rules of `parseFragment`).
