# `packages/memory-store/ts/repo_map/pages/page.ts`

Checks and stores new directory overviews, and decides which stored version a tree shows and why it is stale.

Writes pass through here so that every overview is validated and stored with the state of the directory it describes, which later tells whether it is stale and which checkouts it fits. The reads of the map use the same choice of version.

Consumes:
- The module tree and file headers of a commit, HEAD by default
- The stored overview versions of the directory and of every directory below it, a renamed directory's from its earlier path

Provides:
- The result of writing or confirming an overview; a refusal answers the version the writer's tree shows, with its stale reasons
- The overview each directory shows in a tree (the closest stored version), its stale reasons and, for a renamed directory, the earlier path, used by the whole-map reads, so reads and writes follow one rule
- The one author check for overview and note writes

Invariants:
- A write is checked against a commit, never the working tree: uncommitted files cannot be named in a where-to-change row
- Overviews are chosen children first: a parent's fingerprint digests the texts chosen for its children in the same tree, so the choice needs the versions of everything below a directory
- Author, parts, directory and row paths are checked before the append, the base inside it under the log's lock; a refusal stores no version
- A write gives the parts of an overview; confirming a base version is a call of its own
- A module tree is never changed after it is read: its grouping by directory is cached per tree object

State:
- A weak cache of each tree's paths grouped by directory, in memory

Facts:
- A write opens the overview logs and reads the headers of the whole subtree, so a damaged overview log below a directory fails it
- A carried overview is stored under the new path by a confirm, or a write, naming its version as base
- Where-to-change rows are part of both the stored and the shown text
- The parents' staleness compares that stored text, so changing only a where-to-change row makes the parent's overview stale
- A description is limited to 4,000 characters and may be empty
- Where-to-change paths must be map paths strictly below the directory, without a trailing slash
- A parent's baseline digests the text stored with a child's version while readers see the parts rendered at the read, so a changed rendering marks no parent stale until the child is written anew

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](staleness.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](../module-map/test-support.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](../notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](../notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeOverview`](#interface-writeOverview) | function | ×3 | ×2 | Store a new overview of a directory, written by a reader of the version `base`; a refusal stores nothing. | `packages/memory-store/ts/repo_map/pages/page.ts:255-262` |
| [`changeRowLine`](#interface-changeRowLine) | function | ×2 | ×2 | One where-to-change row as readers see it: the change, then its paths. | `packages/memory-store/ts/repo_map/pages/page.ts:245-247` |
| [`MAX_TEXT_CHARACTERS`](#interface-MAX_TEXT_CHARACTERS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/pages/page.ts:35` |
| [`checkAuthor`](#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line. | `packages/memory-store/ts/repo_map/pages/page.ts:174-177` |
| [`confirmOverview`](#interface-confirmOverview) | function | ×1 | ×0 | Store that the version `base` still holds: a new version with its text and parts, not stale; a refusal stores nothing. | `packages/memory-store/ts/repo_map/pages/page.ts:265-268` |
| [`directoriesFrom`](#interface-directoriesFrom) | function | ×1 | ×2 | `directory` and every directory of `tree` below it, sorted. | `packages/memory-store/ts/repo_map/pages/page.ts:90-93` |
| [`directoryContentsOf`](#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `packages/memory-store/ts/repo_map/pages/page.ts:96-104` |
| [`isOneLine`](#interface-isOneLine) | function | ×1 | ×2 | Whether `value` holds text and, once trimmed, no line break. | `packages/memory-store/ts/repo_map/pages/page.ts:168-171` |
| [`overviewWithReasons`](#interface-overviewWithReasons) | function | ×1 | ×1 | The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none. | `packages/memory-store/ts/repo_map/pages/page.ts:158-165` |
| [`overviewsForTree`](#interface-overviewsForTree) | function | ×1 | ×1 | The overview each directory of `versionsByDirectory` shows in `tree`; a directory missing there counts as having none,… | `packages/memory-store/ts/repo_map/pages/page.ts:129-143` |
| [`DirectoryContents`](#interface-DirectoryContents) | interface | ×0 | ×0 | The own files of a directory with their headers, and its child directories. | `packages/memory-store/ts/repo_map/pages/page.ts:38-41` |

<a id="interface-writeOverview"></a>

**`writeOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:255-262` · function · ×3 files · ×2 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new overview of a directory, written by a reader of the version `base`; a refusal stores nothing.

<a id="interface-changeRowLine"></a>

**`changeRowLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:245-247` · function · ×2 files · ×2 uses

```ts
export function changeRowLine({ change, paths }: ChangeRow): string
```

One where-to-change row as readers see it: the change, then its paths.

<a id="interface-MAX_TEXT_CHARACTERS"></a>

**`MAX_TEXT_CHARACTERS`** · `packages/memory-store/ts/repo_map/pages/page.ts:35` · constant · ×1 files · ×1 uses

```ts
export const MAX_TEXT_CHARACTERS
```

<a id="interface-checkAuthor"></a>

**`checkAuthor`** · `packages/memory-store/ts/repo_map/pages/page.ts:174-177` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line.

<a id="interface-confirmOverview"></a>

**`confirmOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:265-268` · function · ×1 files · ×0 uses

```ts
export async function confirmOverview(confirm: OverviewConfirm): Promise<WriteResult>
```

Store that the version `base` still holds: a new version with its text and parts, not stale; a refusal stores nothing.

<a id="interface-directoriesFrom"></a>

**`directoriesFrom`** · `packages/memory-store/ts/repo_map/pages/page.ts:90-93` · function · ×1 files · ×2 uses

```ts
export function directoriesFrom(tree: ModuleTree, directory: DirectoryPath): DirectoryPath[]
```

`directory` and every directory of `tree` below it, sorted.

<a id="interface-directoryContentsOf"></a>

**`directoryContentsOf`** · `packages/memory-store/ts/repo_map/pages/page.ts:96-104` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

<a id="interface-isOneLine"></a>

**`isOneLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:168-171` · function · ×1 files · ×2 uses

```ts
export function isOneLine(value: string): boolean
```

Whether `value` holds text and, once trimmed, no line break.

<a id="interface-overviewWithReasons"></a>

**`overviewWithReasons`** · `packages/memory-store/ts/repo_map/pages/page.ts:158-165` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none.

<a id="interface-overviewsForTree"></a>

**`overviewsForTree`** · `packages/memory-store/ts/repo_map/pages/page.ts:129-143` · function · ×1 files · ×1 uses

```ts
export function overviewsForTree(
  tree: ModuleTree,
  headers: ReadonlyMap<string, string | null>,
  versionsByDirectory: ReadonlyMap<DirectoryPath, readonly StoredOverview[]>,
): Map<DirectoryPath, StoredOverview>
```

The overview each directory of `versionsByDirectory` shows in `tree`; a directory missing there counts as having none,
which can change the version its parent shows.

<a id="interface-DirectoryContents"></a>

**`DirectoryContents`** · `packages/memory-store/ts/repo_map/pages/page.ts:38-41` · interface · ×0 files · ×0 uses

```ts
export interface DirectoryContents
```

The own files of a directory with their headers, and its child directories.
