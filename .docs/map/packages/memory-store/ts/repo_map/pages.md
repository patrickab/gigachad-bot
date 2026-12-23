# `packages/memory-store/ts/repo_map/pages`

?

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`overviews.ts`](pages/overviews.ts.md) | Stored versions of directory overviews: one add-only log per directory, with compare-and-append against a base version. |
| [`page.ts`](pages/page.ts.md)           | The page of a directory at a commit and the writing of its overview: `readPage` and `writeOverview`. |
| [`render.ts`](pages/render.ts.md)       | Renders a directory page as compact markdown for agents (tool answers, contexts) and people (the CLI). |
| [`staleness.ts`](pages/staleness.ts.md) | The single staleness rule of overviews: the baseline of a page and the reasons between two baselines. Pure, no I/O. |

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
| [`checkAuthor`](pages/page.ts.md#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. | `packages/memory-store/ts/repo_map/pages/page.ts:208-211` |
| [`directoryContentsOf`](pages/page.ts.md#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `packages/memory-store/ts/repo_map/pages/page.ts:105-113` |
| [`latestOverviews`](pages/overviews.ts.md#interface-latestOverviews) | function | ×1 | ×1 | The latest version of each of `directories` that has one; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` |
| [`overviewWithReasons`](pages/page.ts.md#interface-overviewWithReasons) | function | ×1 | ×1 | The latest overview of `directory` with its stale reasons for `contents`; null when it has none. | `packages/memory-store/ts/repo_map/pages/page.ts:148-155` |
| [`readPage`](pages/page.ts.md#interface-readPage) | function | ×1 | ×0 | The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons. | `packages/memory-store/ts/repo_map/pages/page.ts:179-200` |
| [`renderPage`](pages/render.ts.md#interface-renderPage) | function | ×1 | ×0 | The page as markdown: title, overview, files with headers, child directories; empty sections left out. | `packages/memory-store/ts/repo_map/pages/render.ts:61-67` |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | function | ×1 | ×0 | Store a new version of the overview of `write.directory` when `write.base` is its latest. | `packages/memory-store/ts/repo_map/pages/page.ts:318-337` |

**`changeRowLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:293-295` · function · ×2 files · ×2 uses

```ts
export function changeRowLine({ change, paths }: ChangeRow): string
```

One where-to-change row as readers see it: the change, then its paths.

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

**`latestOverviews`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` · function · ×1 files · ×1 uses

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

**`renderPage`** · `packages/memory-store/ts/repo_map/pages/render.ts:61-67` · function · ×1 files · ×0 uses

```ts
export function renderPage(page: Page): string
```

The page as markdown: title, overview, files with headers, child directories; empty sections left out.

**`writeOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:318-337` · function · ×1 files · ×0 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new version of the overview of `write.directory` when `write.base` is its latest.

- `text` writes free prose, `parts` a structured overview, neither confirms the latest version
- Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing
