# `packages/memory-store/ts/repo_map/pages`

Checks and stores the overview of each directory, and decides which version is shown and when it is out of date.

An overview explains what a directory is for and how its parts fit together. The reads of the map in `notes/` and the views take from here which version each directory shows and why it is stale.

A write names the version its writer read and is validated against the tree of a commit, HEAD unless the caller names another. It is then stored with a fingerprint of the directory: its files, their header comments and the overviews of its subdirectories. A later read takes the fingerprint again and shows the version that differs from it in the fewest points, the newest of those on a tie, with every difference as a reason why it is stale. So an overview one worktree writes for changed code does not replace one that still fits another checkout. The choice runs from the deepest directories upwards, because the text chosen for a child is part of its parent's fingerprint. A write is refused when another version than the one it names already fits the writer's tree, or when it names none of the directory's versions although there are some; this is judged under the lock of that directory's log. Otherwise it is stored, also when versions for other trees were written meanwhile. Of two writers in trees of the same content working from the same version one is refused and gets the other's text.

A directory without any version of its own shows the versions of the directory it was renamed from, as git's history tells it (`../folder-moves.ts`), with their paths read under the new name and marked with the earlier path. Their log stays as it is; a confirm or rewrite based on one of them stores the text under the new path.

## Boundaries

- A write is checked against a commit, never the working tree (`page.ts`): a file missing from that commit cannot be named in a where-to-change row; for a coder the agent factory passes a snapshot commit that holds its uncommitted files
- The staleness rule stays pure, without file access (`staleness.ts`)

## Where to change

- Add or limit a part of a directory overview: `packages/memory-store/ts/repo_map/pages/overviews.ts`, `packages/memory-store/ts/repo_map/pages/page.ts`
- Change what makes an overview stale: `packages/memory-store/ts/repo_map/pages/staleness.ts`
- Change which stored version of an overview a reader gets, a renamed directory's too, or when a write is refused: `packages/memory-store/ts/repo_map/pages/overviews.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`overviews.ts`](pages/overviews.ts.md) | Stores every version of each directory's overview in an append-only log per directory, and picks the closest one. |
| [`page.ts`](pages/page.ts.md)           | Checks and stores new directory overviews, and decides which stored version a tree shows and why it is stale. |
| [`staleness.ts`](pages/staleness.ts.md) | The one rule that decides whether a directory's overview is out of date, and why. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | function | ×3 | ×2 | Store a new overview of a directory, written by a reader of the version `base`; a refusal stores nothing. | `packages/memory-store/ts/repo_map/pages/page.ts:255-262` |
| [`changeRowLine`](pages/page.ts.md#interface-changeRowLine) | function | ×2 | ×2 | One where-to-change row as readers see it: the change, then its paths. | `packages/memory-store/ts/repo_map/pages/page.ts:245-247` |
| [`MAX_TEXT_CHARACTERS`](pages/page.ts.md#interface-MAX_TEXT_CHARACTERS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/pages/page.ts:35` |
| [`StoredOverview`](pages/overviews.ts.md#interface-StoredOverview) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:23-35` |
| [`checkAuthor`](pages/page.ts.md#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line. | `packages/memory-store/ts/repo_map/pages/page.ts:174-177` |
| [`confirmOverview`](pages/page.ts.md#interface-confirmOverview) | function | ×1 | ×0 | Store that the version `base` still holds: a new version with its text and parts, not stale; a refusal stores nothing. | `packages/memory-store/ts/repo_map/pages/page.ts:265-268` |
| [`directoriesFrom`](pages/page.ts.md#interface-directoriesFrom) | function | ×1 | ×2 | `directory` and every directory of `tree` below it, sorted. | `packages/memory-store/ts/repo_map/pages/page.ts:90-93` |
| [`directoryContentsOf`](pages/page.ts.md#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `packages/memory-store/ts/repo_map/pages/page.ts:96-104` |
| [`isOneLine`](pages/page.ts.md#interface-isOneLine) | function | ×1 | ×2 | Whether `value` holds text and, once trimmed, no line break. | `packages/memory-store/ts/repo_map/pages/page.ts:168-171` |
| [`overviewVersionsInTree`](pages/overviews.ts.md#interface-overviewVersionsInTree) | function | ×1 | ×2 | `overviewVersions` for `directories` of `tree`, the tree of `commit`; one without any version has those of the… | `packages/memory-store/ts/repo_map/pages/overviews.ts:105-128` |
| [`overviewWithReasons`](pages/page.ts.md#interface-overviewWithReasons) | function | ×1 | ×1 | The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none. | `packages/memory-store/ts/repo_map/pages/page.ts:158-165` |
| [`overviewsForTree`](pages/page.ts.md#interface-overviewsForTree) | function | ×1 | ×1 | The overview each directory of `versionsByDirectory` shows in `tree`; a directory missing there counts as having none,… | `packages/memory-store/ts/repo_map/pages/page.ts:129-143` |

**`writeOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:255-262` · function · ×3 files · ×2 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new overview of a directory, written by a reader of the version `base`; a refusal stores nothing.

**`changeRowLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:245-247` · function · ×2 files · ×2 uses

```ts
export function changeRowLine({ change, paths }: ChangeRow): string
```

One where-to-change row as readers see it: the change, then its paths.

**`MAX_TEXT_CHARACTERS`** · `packages/memory-store/ts/repo_map/pages/page.ts:35` · constant · ×1 files · ×1 uses

```ts
export const MAX_TEXT_CHARACTERS
```

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:23-35` · interface · ×1 files · ×1 uses

```ts
export interface StoredOverview
```

**`checkAuthor`** · `packages/memory-store/ts/repo_map/pages/page.ts:174-177` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line.

**`confirmOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:265-268` · function · ×1 files · ×0 uses

```ts
export async function confirmOverview(confirm: OverviewConfirm): Promise<WriteResult>
```

Store that the version `base` still holds: a new version with its text and parts, not stale; a refusal stores nothing.

**`directoriesFrom`** · `packages/memory-store/ts/repo_map/pages/page.ts:90-93` · function · ×1 files · ×2 uses

```ts
export function directoriesFrom(tree: ModuleTree, directory: DirectoryPath): DirectoryPath[]
```

`directory` and every directory of `tree` below it, sorted.

**`directoryContentsOf`** · `packages/memory-store/ts/repo_map/pages/page.ts:96-104` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

**`isOneLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:168-171` · function · ×1 files · ×2 uses

```ts
export function isOneLine(value: string): boolean
```

Whether `value` holds text and, once trimmed, no line break.

**`overviewVersionsInTree`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:105-128` · function · ×1 files · ×2 uses

```ts
export async function overviewVersionsInTree(
  repositoryDir: string,
  store: ResolvedStore,
  tree: ModuleTree,
  directories: readonly DirectoryPath[],
  commit = "HEAD",
): Promise<Map<DirectoryPath, StoredOverview[]>>
```

`overviewVersions` for `directories` of `tree`, the tree of `commit`; one without any version has those of the directory
it was renamed from, their paths read under the new one.

**`overviewWithReasons`** · `packages/memory-store/ts/repo_map/pages/page.ts:158-165` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The overview of `directory` in `overviews` with its stale reasons for `contents`; null when it has none.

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
