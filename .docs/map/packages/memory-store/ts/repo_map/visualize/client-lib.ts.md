# `packages/memory-store/ts/repo_map/visualize/client-lib.ts`

Shared pure helpers of the map viewer's browser code: URL fragments, state colours, escaping, start page entries.

Holds the rules several viewer panels must agree on, kept free of page access so they work outside a browser. The most important one is the URL fragment, which records the open repository and the selected file or directory.

Consumes:
- The viewer's graph shape and the known-repository listing

Provides:
- The fragment format and its reader: reading a written fragment gives back its target, except a selection without a repository, which is dropped
- One colour, label and display order per file state for every panel and the start page
- The HTML of a start page entry, with repository names, paths, summaries and messages escaped

Invariants:
- No page access and only type imports, so nothing of Node or Bun reaches the browser bundle
- Node ids: a file is its path, a directory its path plus `/`, the root `/`

Facts:
- An absent fragment opens the static copy's preset repository, while `#/` always means the start page
- The root selection gives a double slash (`#/repo//`): it is intended, not a duplicate separator
- A fragment part that does not decode is kept as written, so unless a repository or node bears exactly that text it fails later as unknown
- A helper used by one panel only belongs in that panel's own `client/*-lib.ts`
- Start page counts cover files only, not directories

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](client/app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`](client/canvas-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](client/canvas.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts`](client/palette-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts`](client/sidebar-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](client/sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](client/wiki-lib.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`escapeHtml`](#interface-escapeHtml) | function | ×4 | ×30 | Escape a string for use as HTML text or a quoted attribute value. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:61-63` |
| [`parentId`](#interface-parentId) | function | ×4 | ×4 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:20-25` |
| [`ROOT_ID`](#interface-ROOT_ID) | constant | ×3 | ×7 | The id of the root directory node. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:17` |
| [`STATE_LABELS`](#interface-STATE_LABELS) | constant | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:45-50` |
| [`ancestorIds`](#interface-ancestorIds) | function | ×3 | ×3 | The directories that must be open for the row of `id` to show, outermost first; [] for the root. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:28-32` |
| [`STATE_COLORS`](#interface-STATE_COLORS) | constant | ×2 | ×5 | One fixed colour per state, shared by every panel and the start page. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:38-43` |
| [`STATE_ORDER`](#interface-STATE_ORDER) | constant | ×2 | ×5 | The order of the canvas legend and of the start page's counts: what needs attention first. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:35` |
| [`FragmentTarget`](#interface-FragmentTarget) | interface | ×1 | ×3 | What the URL fragment names: a repository (null: the start view) and a selected node id within it. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:68-71` |
| [`GraphLoad`](#interface-GraphLoad) | type | ×1 | ×1 | Where the load of one repository's graph stands on the start page. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:143-146` |
| [`documentTitle`](#interface-documentTitle) | function | ×1 | ×2 | `&lt;selection> · &lt;repository> · repo-map`, `&lt;repository> · repo-map` or `repo-map`; the selection is the node id. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:126-130` |
| [`fragmentOf`](#interface-fragmentOf) | function | ×1 | ×1 | The fragment that names `target`; a selection without repository is dropped. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:79-85` |
| [`parseErrorNotice`](#interface-parseErrorNotice) | function | ×1 | ×1 | The page's notice of files that parsed with errors; null for none, so nothing is shown. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:158-161` |
| [`parseFragment`](#interface-parseFragment) | function | ×1 | ×2 | What a fragment names. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:94-105` |
| [`repositoryEntryHtml`](#interface-repositoryEntryHtml) | function | ×1 | ×2 | A start page entry: an available repository links to its graph, one that is not available shows its last path (`load`… | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:164-172` |
| [`summarizeGraph`](#interface-summarizeGraph) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:150-155` |
| [`RepositorySummary`](#interface-RepositorySummary) | interface | ×0 | ×0 | What the start page shows of an available repository, derived from its graph. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:135-140` |
| [`repositoryFragment`](#interface-repositoryFragment) | function | ×0 | ×0 | The fragment that shows a repository's graph without selection. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:116-118` |
| [`repositoryOfFragment`](#interface-repositoryOfFragment) | function | ×0 | ×0 | The repository a fragment shows, null for the start page (rules of `parseFragment`). | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:121-123` |

<a id="interface-escapeHtml"></a>

**`escapeHtml`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:61-63` · function · ×4 files · ×30 uses

```ts
export function escapeHtml(value: string): string
```

Escape a string for use as HTML text or a quoted attribute value.

<a id="interface-parentId"></a>

**`parentId`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:20-25` · function · ×4 files · ×4 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

<a id="interface-ROOT_ID"></a>

**`ROOT_ID`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:17` · constant · ×3 files · ×7 uses

```ts
export const ROOT_ID
```

The id of the root directory node.

<a id="interface-STATE_LABELS"></a>

**`STATE_LABELS`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:45-50` · constant · ×3 files · ×5 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

<a id="interface-ancestorIds"></a>

**`ancestorIds`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:28-32` · function · ×3 files · ×3 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories that must be open for the row of `id` to show, outermost first; [] for the root.

<a id="interface-STATE_COLORS"></a>

**`STATE_COLORS`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:38-43` · constant · ×2 files · ×5 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

One fixed colour per state, shared by every panel and the start page.

<a id="interface-STATE_ORDER"></a>

**`STATE_ORDER`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:35` · constant · ×2 files · ×5 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

The order of the canvas legend and of the start page's counts: what needs attention first.

<a id="interface-FragmentTarget"></a>

**`FragmentTarget`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:68-71` · interface · ×1 files · ×3 uses

```ts
export interface FragmentTarget
```

What the URL fragment names: a repository (null: the start view) and a selected node id within it.

<a id="interface-GraphLoad"></a>

**`GraphLoad`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:143-146` · type · ×1 files · ×1 uses

```ts
export type GraphLoad
```

Where the load of one repository's graph stands on the start page.

<a id="interface-documentTitle"></a>

**`documentTitle`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:126-130` · function · ×1 files · ×2 uses

```ts
export function documentTitle(target: FragmentTarget): string
```

`<selection> · <repository> · repo-map`, `<repository> · repo-map` or `repo-map`; the selection is the node id.

<a id="interface-fragmentOf"></a>

**`fragmentOf`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:79-85` · function · ×1 files · ×1 uses

```ts
export function fragmentOf(target: FragmentTarget): string
```

The fragment that names `target`; a selection without repository is dropped.

<a id="interface-parseErrorNotice"></a>

**`parseErrorNotice`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:158-161` · function · ×1 files · ×1 uses

```ts
export function parseErrorNotice(parseErrorFileCount: number): string | null
```

The page's notice of files that parsed with errors; null for none, so nothing is shown.

<a id="interface-parseFragment"></a>

**`parseFragment`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:94-105` · function · ×1 files · ×2 uses

```ts
export function parseFragment(fragment: string, openRepository: string | null = null): FragmentTarget
```

What a fragment names.

- No fragment (`location.hash` is ""): `openRepository`, the static copy's choice, without selection
- `#/` or a fragment without the `#/` prefix: the start view
- A part that does not decode stays as written, so it fails as an unknown repository or node

<a id="interface-repositoryEntryHtml"></a>

**`repositoryEntryHtml`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:164-172` · function · ×1 files · ×2 uses

```ts
export function repositoryEntryHtml(repository: KnownRepository, load: GraphLoad): string
```

A start page entry: an available repository links to its graph, one that is not available shows its last path (`load` unused).

<a id="interface-summarizeGraph"></a>

**`summarizeGraph`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:150-155` · function · ×1 files · ×1 uses

```ts
export function summarizeGraph(graph: Pick<MapGraph, "nodes">): RepositorySummary
```

<a id="interface-RepositorySummary"></a>

**`RepositorySummary`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:135-140` · interface · ×0 files · ×0 uses

```ts
export interface RepositorySummary
```

What the start page shows of an available repository, derived from its graph.

<a id="interface-repositoryFragment"></a>

**`repositoryFragment`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:116-118` · function · ×0 files · ×0 uses

```ts
export function repositoryFragment(name: string): string
```

The fragment that shows a repository's graph without selection.

<a id="interface-repositoryOfFragment"></a>

**`repositoryOfFragment`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:121-123` · function · ×0 files · ×0 uses

```ts
export function repositoryOfFragment(fragment: string, openRepository: string | null = null): string | null
```

The repository a fragment shows, null for the start page (rules of `parseFragment`).
