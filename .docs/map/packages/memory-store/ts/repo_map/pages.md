# `packages/memory-store/ts/repo_map/pages`

Reads, checks and stores the overview of each directory, and decides when an overview is out of date.

An overview explains what a directory is for and how its parts fit together. A directory's page combines it with the directory's files, their notes and its subdirectories.

A write names the version its writer read and is validated against the tree of a commit, HEAD unless the caller names another. It is then stored with a fingerprint of the directory: its files, their header comments and the overviews of its subdirectories. A later read takes the fingerprint again and shows the newest version that matches it, else the newest of all with every difference as a reason why it is stale. So an overview one worktree writes for changed code leaves the overview in other checkouts as it is. The choice runs from the deepest directories upwards, because the text chosen for a child is part of its parent's fingerprint. A write is accepted when its version is the one this choice gives for the writer's tree, compared under the lock of that directory's log; of two writers in one tree working from the same version one is refused and gets the other's text.

## Boundaries

- Reads a commit, never the working tree: a file missing from that commit is not on a page and cannot be named in a where-to-change row; for a coder the agent factory passes a snapshot commit that holds its uncommitted files
- The staleness rule and the page rendering stay pure, without file access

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
| [`page.ts`](pages/page.ts.md)           | Reads a directory's page (overview, files with notes, subdirectories) and checks and stores new overviews. |
| [`render.ts`](pages/render.ts.md)       | Turns a directory's overview into markdown; agents see it when their overview write names an outdated base. |
| [`staleness.ts`](pages/staleness.ts.md) | The one rule that decides whether a directory's overview is out of date, and why. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`changeRowLine`](pages/page.ts.md#interface-changeRowLine) | function | ×2 | ×2 | One where-to-change row as readers see it: the change, then its paths. | `packages/memory-store/ts/repo_map/pages/page.ts:293-295` |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | function | ×2 | ×1 | Store a new version of the overview of `write.directory` when `write.base` is its latest. | `packages/memory-store/ts/repo_map/pages/page.ts:318-337` |
| [`StoredOverview`](pages/overviews.ts.md#interface-StoredOverview) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:33-45` |
| [`checkAuthor`](pages/page.ts.md#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. | `packages/memory-store/ts/repo_map/pages/page.ts:208-211` |
| [`directoryContentsOf`](pages/page.ts.md#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `packages/memory-store/ts/repo_map/pages/page.ts:105-113` |
| [`latestOverviews`](pages/overviews.ts.md#interface-latestOverviews) | function | ×1 | ×2 | The latest version of each of `directories` that has one; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` |
| [`overviewWithReasons`](pages/page.ts.md#interface-overviewWithReasons) | function | ×1 | ×1 | The latest overview of `directory` with its stale reasons for `contents`; null when it has none. | `packages/memory-store/ts/repo_map/pages/page.ts:148-155` |
| [`readPage`](pages/page.ts.md#interface-readPage) | function | ×1 | ×0 | The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons. | `packages/memory-store/ts/repo_map/pages/page.ts:179-200` |
| [`renderPage`](pages/render.ts.md#interface-renderPage) | function | ×1 | ×0 | The page's title and overview as markdown. | `packages/memory-store/ts/repo_map/pages/render.ts:31-34` |

**`changeRowLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:293-295` · function · ×2 files · ×2 uses

```ts
export function changeRowLine({ change, paths }: ChangeRow): string
```

One where-to-change row as readers see it: the change, then its paths.

**`writeOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:318-337` · function · ×2 files · ×1 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new version of the overview of `write.directory` when `write.base` is its latest.

- `text` writes free prose, `parts` a structured overview, neither confirms the latest version
- Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:33-45` · interface · ×1 files · ×1 uses

```ts
export interface StoredOverview
```

**`checkAuthor`** · `packages/memory-store/ts/repo_map/pages/page.ts:208-211` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes.

**`directoryContentsOf`** · `packages/memory-store/ts/repo_map/pages/page.ts:105-113` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

**`latestOverviews`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` · function · ×1 files · ×2 uses

```ts
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>>
```

The latest version of each of `directories` that has one; creates nothing.

**`overviewWithReasons`** · `packages/memory-store/ts/repo_map/pages/page.ts:148-155` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The latest overview of `directory` with its stale reasons for `contents`; null when it has none.

**`readPage`** · `packages/memory-store/ts/repo_map/pages/page.ts:179-200` · function · ×1 files · ×0 uses

```ts
export async function readPage(
  repositoryDir: string,
  directory: DirectoryPath,
  options: StoreOptions & { commit?: string },
): Promise<Page>
```

The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons.

**`renderPage`** · `packages/memory-store/ts/repo_map/pages/render.ts:31-34` · function · ×1 files · ×0 uses

```ts
export function renderPage({ directory, overview }: Pick<Page, "directory" | "overview">): string
```

The page's title and overview as markdown.
