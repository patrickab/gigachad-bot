# `ts/pages/page.ts`

Reads a directory page at a commit and writes directory overviews with staleness tracking.

A page holds the overview with stale reasons, own files with headers or notes, and child directories. Reads use the tree of a commit, never the working tree.

Consumes:
- ts/module-map (readTreeAt, readHeadersAt)
- headCommit (ts/git.ts)
- ts/pages/overviews.ts and staleness.ts
- readEntries (ts/notes/read.ts)
- resolveStore

Provides:
- readPage, writeOverview
- checkAuthor (shared with note writers)
- directoryContentsOf, overviewWithReasons (used by ts/notes/snapshot.ts)

Invariants:
- An overview is free prose or structured parts, never both (invalid_overview); text and description limit 4,000 characters
- Checks run author, text/parts, directory, then where-to-change paths at the commit, before any append
- A stale `base` returns {ok:false, reason: stale_base, current} and writes nothing
- A structured version stores the rendering including where-to-change rows; readers see text without them; parents' baselines compare the stored text
- Overview staleness never looks at notes
- A ModuleTree is never mutated after it is read: its paths grouped by parent are cached per tree object

State:
- A WeakMap from each ModuleTree to its paths grouped by parent directory, in tree order, built on first lookup

Facts:
- Grouping once per tree keeps reading every page of a snapshot linear in the tree's paths instead of directories times paths

## Directory

- [`ts/pages/`](../pages.md)

## Imports

- [`ts/git.ts`](../git.ts.md)
- [`ts/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`ts/module-map/tree.ts`](../module-map/tree.ts.md)
- [`ts/notes/read.ts`](../notes/read.ts.md)
- [`ts/pages/overviews.ts`](overviews.ts.md)
- [`ts/pages/staleness.ts`](staleness.ts.md)
- [`ts/store.ts`](../store.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`ts/notes/write.ts`](../notes/write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkAuthor`](#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. | `ts/pages/page.ts:208-211` |
| [`directoryContentsOf`](#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `ts/pages/page.ts:105-113` |
| [`overviewWithReasons`](#interface-overviewWithReasons) | function | ×1 | ×1 | The latest overview of `directory` with its stale reasons for `contents`; null when it has none. | `ts/pages/page.ts:148-155` |
| [`readPage`](#interface-readPage) | function | ×1 | ×0 | The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons. | `ts/pages/page.ts:179-200` |
| [`writeOverview`](#interface-writeOverview) | function | ×1 | ×0 | Store a new version of the overview of `write.directory` when `write.base` is its latest. | `ts/pages/page.ts:322-341` |
| [`DirectoryContents`](#interface-DirectoryContents) | interface | ×0 | ×0 | The own files of a directory with their headers, and its child directories. | `ts/pages/page.ts:50-53` |

<a id="interface-checkAuthor"></a>

**`checkAuthor`** · `ts/pages/page.ts:208-211` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes.

<a id="interface-directoryContentsOf"></a>

**`directoryContentsOf`** · `ts/pages/page.ts:105-113` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

<a id="interface-overviewWithReasons"></a>

**`overviewWithReasons`** · `ts/pages/page.ts:148-155` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The latest overview of `directory` with its stale reasons for `contents`; null when it has none.

<a id="interface-readPage"></a>

**`readPage`** · `ts/pages/page.ts:179-200` · function · ×1 files · ×0 uses

```ts
export async function readPage(
  repositoryDir: string,
  directory: DirectoryPath,
  options: StoreOptions & { commit?: string },
): Promise<Page>
```

The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons.

<a id="interface-writeOverview"></a>

**`writeOverview`** · `ts/pages/page.ts:322-341` · function · ×1 files · ×0 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new version of the overview of `write.directory` when `write.base` is its latest.

- `text` writes free prose, `parts` a structured overview, neither confirms the latest version
- Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing

<a id="interface-DirectoryContents"></a>

**`DirectoryContents`** · `ts/pages/page.ts:50-53` · interface · ×0 files · ×0 uses

```ts
export interface DirectoryContents
```

The own files of a directory with their headers, and its child directories.
