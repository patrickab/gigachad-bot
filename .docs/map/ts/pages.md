# `ts/pages`

Reads and writes directory pages: overviews stored as versioned logs, with stale reasons and markdown rendering.

An overview goes stale when the headers of its files or its child overviews change, found by comparing stored digests with current ones. Pages are read at a commit, never from the working tree. The author check here is shared with note writers.

## Boundaries

- Depends on module-map and notes
- staleness.ts and render.ts are pure

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`overviews.ts`](pages/overviews.ts.md) | Stores and reads the versions of directory overviews in one add-only log per directory. |
| [`page.ts`](pages/page.ts.md)           | Reads a directory page at a commit and writes directory overviews with staleness tracking. |
| [`render.ts`](pages/render.ts.md)       | Renders a directory page as compact markdown for agents and the CLI. |
| [`staleness.ts`](pages/staleness.ts.md) | The single rule deciding why a directory overview is stale, by comparing digests of headers and child overviews. |

## Imports from

- [`ts/`](../ts.md)
- [`ts/module-map/`](module-map.md)
- [`ts/notes/`](notes.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/notes/`](notes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkAuthor`](pages/page.ts.md#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. | `ts/pages/page.ts:208-211` |
| [`directoryContentsOf`](pages/page.ts.md#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `ts/pages/page.ts:105-113` |
| [`latestOverviews`](pages/overviews.ts.md#interface-latestOverviews) | function | ×1 | ×1 | The latest version of each of `directories` that has one; creates nothing. | `ts/pages/overviews.ts:132-144` |
| [`overviewWithReasons`](pages/page.ts.md#interface-overviewWithReasons) | function | ×1 | ×1 | The latest overview of `directory` with its stale reasons for `contents`; null when it has none. | `ts/pages/page.ts:148-155` |
| [`readPage`](pages/page.ts.md#interface-readPage) | function | ×1 | ×0 | The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons. | `ts/pages/page.ts:179-200` |
| [`renderPage`](pages/render.ts.md#interface-renderPage) | function | ×1 | ×0 | The page as markdown: title, overview, files with headers, child directories; empty sections left out. | `ts/pages/render.ts:61-67` |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | function | ×1 | ×0 | Store a new version of the overview of `write.directory` when `write.base` is its latest. | `ts/pages/page.ts:322-341` |

**`checkAuthor`** · `ts/pages/page.ts:208-211` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes.

**`directoryContentsOf`** · `ts/pages/page.ts:105-113` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

**`latestOverviews`** · `ts/pages/overviews.ts:132-144` · function · ×1 files · ×1 uses

```ts
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>>
```

The latest version of each of `directories` that has one; creates nothing.

**`overviewWithReasons`** · `ts/pages/page.ts:148-155` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The latest overview of `directory` with its stale reasons for `contents`; null when it has none.

**`readPage`** · `ts/pages/page.ts:179-200` · function · ×1 files · ×0 uses

```ts
export async function readPage(
  repositoryDir: string,
  directory: DirectoryPath,
  options: StoreOptions & { commit?: string },
): Promise<Page>
```

The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons.

**`renderPage`** · `ts/pages/render.ts:61-67` · function · ×1 files · ×0 uses

```ts
export function renderPage(page: Page): string
```

The page as markdown: title, overview, files with headers, child directories; empty sections left out.

**`writeOverview`** · `ts/pages/page.ts:322-341` · function · ×1 files · ×0 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new version of the overview of `write.directory` when `write.base` is its latest.

- `text` writes free prose, `parts` a structured overview, neither confirms the latest version
- Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing
