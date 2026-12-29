# `packages/memory-store/ts/repo_map/visualize/client-lib.ts`

Shared pure helpers of the map viewer: node ids, URL fragments, state colours, escaping and start page entries.

Holds the rules several parts of the viewer must agree on, kept free of page access so they work outside a browser. The most important one is the URL fragment, which records the open repository and the selected file or directory.

Consumes:
- The viewer's graph shape and the known-repository listing
- The root directory's repository path from `repo_map/paths.ts`, which needs no Node or Bun at run time

Provides:
- The fragment format and its reader: reading a written fragment gives back its target, except a selection without a repository, which is dropped
- The node id of a directory path, and of a node's parent and ancestors
- One colour, label and display order per file state for every panel and the start page
- The one derivation of a repository's summary from its graph, used by the server and by the static copy
- The HTML of a start page entry, with repository names, paths, summaries and messages escaped
- The message text of a caught error, for the browser panels and the server

Invariants:
- No page access, and nothing it imports at run time needs Node or Bun, since it is part of the browser bundle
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
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](client/app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`](client/canvas-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](client/canvas.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](client/data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts`](client/palette-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](client/palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts`](client/sidebar-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](client/sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts`](client/test-fixtures.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](client/wiki-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](client/wiki.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](graph.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`errorMessage`](#interface-errorMessage) | function | ×5 | ×8 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:61-63` |
| [`escapeHtml`](#interface-escapeHtml) | function | ×4 | ×30 | Safe as HTML text and as a quoted attribute value. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:57-59` |
| [`ROOT_ID`](#interface-ROOT_ID) | constant | ×3 | ×7 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:10` |
| [`STATE_LABELS`](#interface-STATE_LABELS) | constant | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:41-46` |
| [`directoryId`](#interface-directoryId) | function | ×3 | ×10 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:12-14` |
| [`parentId`](#interface-parentId) | function | ×3 | ×3 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:17-22` |
| [`RepositorySummary`](#interface-RepositorySummary) | interface | ×2 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:123-127` |
| [`STATE_COLORS`](#interface-STATE_COLORS) | constant | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:34-39` |
| [`STATE_ORDER`](#interface-STATE_ORDER) | constant | ×2 | ×5 | What needs attention first. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:32` |
| [`ancestorIds`](#interface-ancestorIds) | function | ×2 | ×2 | The directories above `id`, outermost first; [] for the root. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:25-29` |
| [`summarizeGraph`](#interface-summarizeGraph) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:134-139` |
| [`FragmentTarget`](#interface-FragmentTarget) | interface | ×1 | ×3 | `repository` null is the start view. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:66-69` |
| [`SummaryLoad`](#interface-SummaryLoad) | type | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:129-132` |
| [`documentTitle`](#interface-documentTitle) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:117-121` |
| [`fragmentOf`](#interface-fragmentOf) | function | ×1 | ×1 | `#/&lt;repository>/&lt;node id>`, the id's slashes kept readable; a selection without repository is dropped. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:77-83` |
| [`parseErrorNotice`](#interface-parseErrorNotice) | function | ×1 | ×1 | Null for no such file. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:142-145` |
| [`parseFragment`](#interface-parseFragment) | function | ×1 | ×2 | The inverse of `fragmentOf`. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:92-103` |
| [`repositoryEntryHtml`](#interface-repositoryEntryHtml) | function | ×1 | ×2 | `load` is unused for a repository that is not available. | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:148-156` |
| [`repositoryFragment`](#interface-repositoryFragment) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client-lib.ts:113-115` |

<a id="interface-errorMessage"></a>

**`errorMessage`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:61-63` · function · ×5 files · ×8 uses

```ts
export function errorMessage(error: unknown): string
```

<a id="interface-escapeHtml"></a>

**`escapeHtml`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:57-59` · function · ×4 files · ×30 uses

```ts
export function escapeHtml(value: string): string
```

Safe as HTML text and as a quoted attribute value.

<a id="interface-ROOT_ID"></a>

**`ROOT_ID`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:10` · constant · ×3 files · ×7 uses

```ts
export const ROOT_ID
```

<a id="interface-STATE_LABELS"></a>

**`STATE_LABELS`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:41-46` · constant · ×3 files · ×5 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

<a id="interface-directoryId"></a>

**`directoryId`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:12-14` · function · ×3 files · ×10 uses

```ts
export function directoryId(directoryPath: string): string
```

<a id="interface-parentId"></a>

**`parentId`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:17-22` · function · ×3 files · ×3 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

<a id="interface-RepositorySummary"></a>

**`RepositorySummary`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:123-127` · interface · ×2 files · ×4 uses

```ts
export interface RepositorySummary
```

<a id="interface-STATE_COLORS"></a>

**`STATE_COLORS`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:34-39` · constant · ×2 files · ×5 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

<a id="interface-STATE_ORDER"></a>

**`STATE_ORDER`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:32` · constant · ×2 files · ×5 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

What needs attention first.

<a id="interface-ancestorIds"></a>

**`ancestorIds`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:25-29` · function · ×2 files · ×2 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories above `id`, outermost first; [] for the root.

<a id="interface-summarizeGraph"></a>

**`summarizeGraph`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:134-139` · function · ×2 files · ×2 uses

```ts
export function summarizeGraph(graph: Pick<MapGraph, "nodes">): RepositorySummary
```

<a id="interface-FragmentTarget"></a>

**`FragmentTarget`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:66-69` · interface · ×1 files · ×3 uses

```ts
export interface FragmentTarget
```

`repository` null is the start view.

<a id="interface-SummaryLoad"></a>

**`SummaryLoad`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:129-132` · type · ×1 files · ×1 uses

```ts
export type SummaryLoad
```

<a id="interface-documentTitle"></a>

**`documentTitle`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:117-121` · function · ×1 files · ×2 uses

```ts
export function documentTitle(target: FragmentTarget): string
```

<a id="interface-fragmentOf"></a>

**`fragmentOf`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:77-83` · function · ×1 files · ×1 uses

```ts
export function fragmentOf(target: FragmentTarget): string
```

`#/<repository>/<node id>`, the id's slashes kept readable; a selection without repository is dropped.

<a id="interface-parseErrorNotice"></a>

**`parseErrorNotice`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:142-145` · function · ×1 files · ×1 uses

```ts
export function parseErrorNotice(parseErrorFileCount: number): string | null
```

Null for no such file.

<a id="interface-parseFragment"></a>

**`parseFragment`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:92-103` · function · ×1 files · ×2 uses

```ts
export function parseFragment(fragment: string, openRepository: string | null = null): FragmentTarget
```

The inverse of `fragmentOf`.

- No fragment: `openRepository` without selection
- `#/` or a fragment without that prefix: the start view
- A part that does not decode stays as written, so it fails as an unknown repository or node

<a id="interface-repositoryEntryHtml"></a>

**`repositoryEntryHtml`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:148-156` · function · ×1 files · ×2 uses

```ts
export function repositoryEntryHtml(repository: KnownRepository, load: SummaryLoad): string
```

`load` is unused for a repository that is not available.

<a id="interface-repositoryFragment"></a>

**`repositoryFragment`** · `packages/memory-store/ts/repo_map/visualize/client-lib.ts:113-115` · function · ×0 files · ×0 uses

```ts
export function repositoryFragment(name: string): string
```
