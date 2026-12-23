# `packages/memory-store/ts/repo_map/pages/page.ts`

The page of a directory at a commit and the writing of its overview: `readPage` and `writeOverview`.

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
| [`changeRowLine`](#interface-changeRowLine) | function | ×2 | ×2 | One where-to-change row as readers see it: the change, then its paths. | `packages/memory-store/ts/repo_map/pages/page.ts:293-295` |
| [`checkAuthor`](#interface-checkAuthor) | function | ×1 | ×2 | Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes. | `packages/memory-store/ts/repo_map/pages/page.ts:208-211` |
| [`directoryContentsOf`](#interface-directoryContentsOf) | function | ×1 | ×1 | The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none). | `packages/memory-store/ts/repo_map/pages/page.ts:105-113` |
| [`overviewWithReasons`](#interface-overviewWithReasons) | function | ×1 | ×1 | The latest overview of `directory` with its stale reasons for `contents`; null when it has none. | `packages/memory-store/ts/repo_map/pages/page.ts:148-155` |
| [`readPage`](#interface-readPage) | function | ×1 | ×0 | The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons. | `packages/memory-store/ts/repo_map/pages/page.ts:179-200` |
| [`writeOverview`](#interface-writeOverview) | function | ×1 | ×0 | Store a new version of the overview of `write.directory` when `write.base` is its latest. | `packages/memory-store/ts/repo_map/pages/page.ts:318-337` |
| [`DirectoryContents`](#interface-DirectoryContents) | interface | ×0 | ×0 | The own files of a directory with their headers, and its child directories. | `packages/memory-store/ts/repo_map/pages/page.ts:50-53` |

<a id="interface-changeRowLine"></a>

**`changeRowLine`** · `packages/memory-store/ts/repo_map/pages/page.ts:293-295` · function · ×2 files · ×2 uses

```ts
export function changeRowLine({ change, paths }: ChangeRow): string
```

One where-to-change row as readers see it: the change, then its paths.

<a id="interface-checkAuthor"></a>

**`checkAuthor`** · `packages/memory-store/ts/repo_map/pages/page.ts:208-211` · function · ×1 files · ×2 uses

```ts
export function checkAuthor(author: Author): void
```

Throws `invalid_author` unless role and id are each one non-empty line; the one author check of overviews and notes.

<a id="interface-directoryContentsOf"></a>

**`directoryContentsOf`** · `packages/memory-store/ts/repo_map/pages/page.ts:105-113` · function · ×1 files · ×1 uses

```ts
export function directoryContentsOf(
  tree: ModuleTree,
  directory: DirectoryPath,
  headers: ReadonlyMap<string, string | null>,
): DirectoryContents
```

The contents of `directory` in `tree`, each own file with its header from `headers` (absent or null: none).

<a id="interface-overviewWithReasons"></a>

**`overviewWithReasons`** · `packages/memory-store/ts/repo_map/pages/page.ts:148-155` · function · ×1 files · ×1 uses

```ts
export function overviewWithReasons(
  directory: DirectoryPath,
  contents: DirectoryContents,
  overviews: Map<DirectoryPath, StoredOverview>,
): Overview | null
```

The latest overview of `directory` with its stale reasons for `contents`; null when it has none.

<a id="interface-readPage"></a>

**`readPage`** · `packages/memory-store/ts/repo_map/pages/page.ts:179-200` · function · ×1 files · ×0 uses

```ts
export async function readPage(
  repositoryDir: string,
  directory: DirectoryPath,
  options: StoreOptions & { commit?: string },
): Promise<Page>
```

The page of `directory` at `options.commit` (default HEAD) with its overview and stale reasons.

<a id="interface-writeOverview"></a>

**`writeOverview`** · `packages/memory-store/ts/repo_map/pages/page.ts:318-337` · function · ×1 files · ×0 uses

```ts
export async function writeOverview(write: OverviewWrite): Promise<WriteResult>
```

Store a new version of the overview of `write.directory` when `write.base` is its latest.

- `text` writes free prose, `parts` a structured overview, neither confirms the latest version
- Checks run author, text/parts, directory, then the rows' paths at `commit`; a refusal stores nothing

<a id="interface-DirectoryContents"></a>

**`DirectoryContents`** · `packages/memory-store/ts/repo_map/pages/page.ts:50-53` · interface · ×0 files · ×0 uses

```ts
export interface DirectoryContents
```

The own files of a directory with their headers, and its child directories.
