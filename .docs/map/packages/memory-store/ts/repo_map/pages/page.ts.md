# `packages/memory-store/ts/repo_map/pages/page.ts`

Reads a directory's page (overview, files with notes, subdirectories) and checks and stores new overviews.

In this repository only tests read a whole page; agents and people see a directory through the map views. Writes pass through here so that every overview is validated and stored with the state of the directory it describes, which later tells whether it is stale and which checkouts it fits.

Consumes:
- The module tree and file headers of a commit, HEAD by default
- The stored overview versions of the directory and of every directory below it, and per file the note that matches its content at the same commit, else the newest, with its state

Provides:
- A directory's page and the result of writing or confirming its overview
- The overview each directory shows in a tree and its stale reasons, also used by the whole-map snapshot, so page and snapshot follow one rule
- The one author check for overview and note writes

Invariants:
- Reads a commit, never the working tree: uncommitted files are not on the page and cannot be named in a where-to-change row
- Overviews are chosen children first: a parent's fingerprint digests the texts chosen for its children in the same tree, so the choice needs the versions of everything below a directory
- Author, content, directory and row paths are checked before the append, the base inside it under the log's lock; a refusal stores no version
- A write gives free prose or structured parts, never both; neither means confirm
- A module tree is never changed after it is read: its grouping by directory is cached per tree object

State:
- A weak cache of each tree's paths grouped by directory, in memory

Facts:
- A page or write opens the overview logs and reads the headers of the whole subtree, so a damaged overview log below a directory fails both
- Where-to-change rows are part of both the stored and the shown text, although comments in `types.ts` say they are shown nowhere
- The parents' staleness compares that stored text, so changing only a where-to-change row makes the parent's overview stale
- The first line of the stored text, the summary of a structured overview, is what a parent's page shows for a child
- A free-prose overview reads as structured parts without a summary; that missing summary is how it is recognised
- Prose and descriptions are limited to 4,000 characters; a structured description may be empty
- Where-to-change paths must be map paths strictly below the directory, without a trailing slash

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](staleness.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](../notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`changeRowLine`](#interface-changeRowLine) | function | ×2 | ×2 | One where-to-change row as readers see it: the change, then its paths. | `packages/memory-store/ts/repo_map/pages/page.ts:334-336` |
| [`writeOverview`](#interface-writeOverview) | function | ×2 | ×1 | Store a new version of the overview of `write.directory` when `write.base` is the one its page shows at `commit`. | `packages/memory-store/ts/repo_map/pages/page.ts:359-378` |
| [`checkAuthor`](#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. | `packages/memory-store/ts/repo_map/pages/page.ts:250-253` |
| [`directoriesFrom`](#interface-directoriesFrom) | function | ×1 | ×2 | `directory` and every directory of `tree` below it, sorted. | `packages/memory-store/ts/repo_map/pages/page.ts:113-116` |
| [`directoryContentsOf`](#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `packages/memory-store/ts/repo_map/pages/page.ts:119-127` |
| [`overviewWithReasons`](#interface-overviewWithReasons) | function | ×1 | ×1 | The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none. | `packages/memory-store/ts/repo_map/pages/page.ts:190-197` |
| [`overviewsForTree`](#interface-overviewsForTree) | function | ×1 | ×1 | The overview each directory of `versionsByDirectory` shows in `tree`. | `packages/memory-store/ts/repo_map/pages/page.ts:151-165` |
| [`readPage`](#interface-readPage) | function | ×1 | ×0 | The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons. | `packages/memory-store/ts/repo_map/pages/page.ts:221-242` |
| [`DirectoryContents`](#interface-DirectoryContents) | interface | ×0 | ×0 | The own files of a directory with their headers, and its child directories. | `packages/memory-store/ts/repo_map/pages/page.ts:53-56` |

<a id="interface-changeRowLine"></a>

**`changeRowLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:334-336` · function · ×2 files · ×2 uses

```ts
export function changeRowLine({ change, paths }: ChangeRow): string
```

One where-to-change row as readers see it: the change, then its paths.

<a id="interface-writeOverview"></a>

**`writeOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:359-378` · function · ×2 files · ×1 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new version of the overview of `write.directory` when `write.base` is the one its page shows at `commit`.

- `text` writes free prose, `parts` a structured overview, neither confirms the shown version
- Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing

<a id="interface-checkAuthor"></a>

**`checkAuthor`** · `packages/memory-store/ts/repo_map/pages/page.ts:250-253` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes.

<a id="interface-directoriesFrom"></a>

**`directoriesFrom`** · `packages/memory-store/ts/repo_map/pages/page.ts:113-116` · function · ×1 files · ×2 uses

```ts
export function directoriesFrom(tree: ModuleTree, directory: DirectoryPath): DirectoryPath[]
```

`directory` and every directory of `tree` below it, sorted.

<a id="interface-directoryContentsOf"></a>

**`directoryContentsOf`** · `packages/memory-store/ts/repo_map/pages/page.ts:119-127` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

<a id="interface-overviewWithReasons"></a>

**`overviewWithReasons`** · `packages/memory-store/ts/repo_map/pages/page.ts:190-197` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none.

<a id="interface-overviewsForTree"></a>

**`overviewsForTree`** · `packages/memory-store/ts/repo_map/pages/page.ts:151-165` · function · ×1 files · ×1 uses

```ts
export function overviewsForTree(
  tree: ModuleTree,
  headers: ReadonlyMap<string, string | null>,
  versionsByDirectory: ReadonlyMap<DirectoryPath, readonly StoredOverview[]>,
): Map<DirectoryPath, StoredOverview>
```

The overview each directory of `versionsByDirectory` shows in `tree`.

`versionsByDirectory` must cover every directory below each of its directories: a parent's choice follows its children's.

<a id="interface-readPage"></a>

**`readPage`** · `packages/memory-store/ts/repo_map/pages/page.ts:221-242` · function · ×1 files · ×0 uses

```ts
export async function readPage(
  repositoryDir: string,
  directory: DirectoryPath,
  options: StoreOptions & { commit?: string },
): Promise<Page>
```

The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons.

<a id="interface-DirectoryContents"></a>

**`DirectoryContents`** · `packages/memory-store/ts/repo_map/pages/page.ts:53-56` · interface · ×0 files · ×0 uses

```ts
export interface DirectoryContents
```

The own files of a directory with their headers, and its child directories.
