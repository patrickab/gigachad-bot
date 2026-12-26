# `packages/memory-store/ts/repo_map/pages`

Checks and stores the overview of each directory, and decides which version is shown and when it is out of date.

An overview explains what a directory is for and how its parts fit together. The reads of the map in `notes/` and the views take from here which version each directory shows and why it is stale.

A write names the version its writer read and is validated against the tree of a commit, HEAD unless the caller names another. It is then stored with a fingerprint of the directory: its files, their header comments and the overviews of its subdirectories. A later read takes the fingerprint again and shows the newest version that matches it, else the newest of all with every difference as a reason why it is stale. So an overview one worktree writes for changed code leaves the overview in other checkouts as it is. The choice runs from the deepest directories upwards, because the text chosen for a child is part of its parent's fingerprint. A write is accepted when its version is the one this choice gives for the writer's tree, compared under the lock of that directory's log; of two writers in one tree working from the same version one is refused and gets the other's text.

## Boundaries

- A write is checked against a commit, never the working tree: a file missing from that commit cannot be named in a where-to-change row; for a coder the agent factory passes a snapshot commit that holds its uncommitted files
- The staleness rule stays pure, without file access

## Where to change

- Add or limit a part of a directory overview: `packages/memory-store/ts/repo_map/pages/overviews.ts`, `packages/memory-store/ts/repo_map/pages/page.ts`
- Change what makes an overview stale: `packages/memory-store/ts/repo_map/pages/staleness.ts`
- Change which stored version of an overview a reader gets: `packages/memory-store/ts/repo_map/pages/overviews.ts`, `packages/memory-store/ts/repo_map/pages/page.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`overviews.ts`](pages/overviews.ts.md) | Stores every version of each directory's overview in an append-only log per directory, and picks the one that fits. |
| [`page.ts`](pages/page.ts.md)           | Checks and stores new directory overviews, and decides which stored version a tree shows and why it is stale. |
| [`staleness.ts`](pages/staleness.ts.md) | The one rule that decides whether a directory's overview is out of date, and why. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`changeRowLine`](pages/page.ts.md#interface-changeRowLine) | function | ×2 | ×2 | One where-to-change row as readers see it: the change, then its paths. | `packages/memory-store/ts/repo_map/pages/page.ts:283-285` |
| [`directoriesFrom`](pages/page.ts.md#interface-directoriesFrom) | function | ×2 | ×3 | `directory` and every directory of `tree` below it, sorted. | `packages/memory-store/ts/repo_map/pages/page.ts:107-110` |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | function | ×2 | ×1 | Store a new version of the overview of `write.directory` when `write.base` is the one its page shows at `commit`. | `packages/memory-store/ts/repo_map/pages/page.ts:308-327` |
| [`StoredOverview`](pages/overviews.ts.md#interface-StoredOverview) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:39-51` |
| [`checkAuthor`](pages/page.ts.md#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. | `packages/memory-store/ts/repo_map/pages/page.ts:199-202` |
| [`directoryContentsOf`](pages/page.ts.md#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `packages/memory-store/ts/repo_map/pages/page.ts:113-121` |
| [`overviewLogFiles`](pages/overviews.ts.md#interface-overviewLogFiles) | function | ×1 | ×1 | The absolute path of every log `overviewVersions` reads for `directories`, whether it exists or not. | `packages/memory-store/ts/repo_map/pages/overviews.ts:120-122` |
| [`overviewVersions`](pages/overviews.ts.md#interface-overviewVersions) | function | ×1 | ×2 | Every version of each of `directories` that has one, oldest first; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:125-139` |
| [`overviewWithReasons`](pages/page.ts.md#interface-overviewWithReasons) | function | ×1 | ×1 | The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none. | `packages/memory-store/ts/repo_map/pages/page.ts:184-191` |
| [`overviewsForTree`](pages/page.ts.md#interface-overviewsForTree) | function | ×1 | ×1 | The overview each directory of `versionsByDirectory` shows in `tree`. | `packages/memory-store/ts/repo_map/pages/page.ts:145-159` |

**`changeRowLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:283-285` · function · ×2 files · ×2 uses

```ts
export function changeRowLine({ change, paths }: ChangeRow): string
```

One where-to-change row as readers see it: the change, then its paths.

**`directoriesFrom`** · `packages/memory-store/ts/repo_map/pages/page.ts:107-110` · function · ×2 files · ×3 uses

```ts
export function directoriesFrom(tree: ModuleTree, directory: DirectoryPath): DirectoryPath[]
```

`directory` and every directory of `tree` below it, sorted.

**`writeOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:308-327` · function · ×2 files · ×1 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new version of the overview of `write.directory` when `write.base` is the one its page shows at `commit`.

- `text` writes free prose, `parts` a structured overview, neither confirms the shown version
- Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:39-51` · interface · ×1 files · ×1 uses

```ts
export interface StoredOverview
```

**`checkAuthor`** · `packages/memory-store/ts/repo_map/pages/page.ts:199-202` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes.

**`directoryContentsOf`** · `packages/memory-store/ts/repo_map/pages/page.ts:113-121` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

**`overviewLogFiles`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:120-122` · function · ×1 files · ×1 uses

```ts
export function overviewLogFiles(store: ResolvedStore, directories: readonly DirectoryPath[]): string[]
```

The absolute path of every log `overviewVersions` reads for `directories`, whether it exists or not.

**`overviewVersions`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:125-139` · function · ×1 files · ×2 uses

```ts
export async function overviewVersions(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview[]>>
```

Every version of each of `directories` that has one, oldest first; creates nothing.

**`overviewWithReasons`** · `packages/memory-store/ts/repo_map/pages/page.ts:184-191` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none.

**`overviewsForTree`** · `packages/memory-store/ts/repo_map/pages/page.ts:145-159` · function · ×1 files · ×1 uses

```ts
export function overviewsForTree(
  tree: ModuleTree,
  headers: ReadonlyMap<string, string | null>,
  versionsByDirectory: ReadonlyMap<DirectoryPath, readonly StoredOverview[]>,
): Map<DirectoryPath, StoredOverview>
```

The overview each directory of `versionsByDirectory` shows in `tree`.

`versionsByDirectory` must cover every directory below each of its directories: a parent's choice follows its children's.
