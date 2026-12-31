# `src/frontend/features/pi/repo-map/repoWiki.ts`

Builds the page tree of the wiki view from the Markdown files in a repository's `.docs` folder.

The wiki view shows a repository's human-readable documentation as nested pages. This file finds the docs folder in the already loaded file tree and turns its files and folders into navigation rows; it reads no file contents.

Consumes:
- The mounted file tree: a repository that is not mounted, or holds no `.docs` folder, has no wiki
- The list of known checkouts, to resolve a repository given by name instead of by path

Provides:
- Wiki rows with `module-map.md` first, then the other pages, then the folders, each sorted by label
- A flat, depth-first list of all page paths of the rows

Invariants:
- A page `X.md` beside a folder `X/` appears only as that folder's own page, never as a second row
- A folder without any page below it and without an own page is dropped

Facts:
- Only the `module-map.md` directly inside `.docs` is put first; one in a subfolder sorts by name
- Only files ending in `.md` count as pages

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](RepoDocs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WikiNode`](#interface-WikiNode) | interface | ×1 | ×2 |  | `src/frontend/features/pi/repo-map/repoWiki.ts:10-17` |
| [`docsFolderOf`](#interface-docsFolderOf) | function | ×1 | ×2 | Null when the repository at `folder` is not mounted or has no `.docs`. | `src/frontend/features/pi/repo-map/repoWiki.ts:26-29` |
| [`repositoryFolder`](#interface-repositoryFolder) | function | ×1 | ×1 | `repo` is a path or a repository name. | `src/frontend/features/pi/repo-map/repoWiki.ts:20-23` |
| [`wikiPages`](#interface-wikiPages) | function | ×1 | ×2 |  | `src/frontend/features/pi/repo-map/repoWiki.ts:60-62` |
| [`wikiTree`](#interface-wikiTree) | function | ×1 | ×1 | Pages before folders, each by label, `module-map.md` first. A page `X.md` beside a folder `X/` is that folder's own… | `src/frontend/features/pi/repo-map/repoWiki.ts:40-58` |

<a id="interface-WikiNode"></a>

**`WikiNode`** · `src/frontend/features/pi/repo-map/repoWiki.ts:10-17` · interface · ×1 files · ×2 uses

```ts
export interface WikiNode
```

<a id="interface-docsFolderOf"></a>

**`docsFolderOf`** · `src/frontend/features/pi/repo-map/repoWiki.ts:26-29` · function · ×1 files · ×2 uses

```ts
export function docsFolderOf(tree: readonly FileTreeNode[], folder: string): FileTreeNode | null
```

Null when the repository at `folder` is not mounted or has no `.docs`.

<a id="interface-repositoryFolder"></a>

**`repositoryFolder`** · `src/frontend/features/pi/repo-map/repoWiki.ts:20-23` · function · ×1 files · ×1 uses

```ts
export function repositoryFolder(repo: string, repositories: readonly PiRepository[]): string | null
```

`repo` is a path or a repository name.

<a id="interface-wikiPages"></a>

**`wikiPages`** · `src/frontend/features/pi/repo-map/repoWiki.ts:60-62` · function · ×1 files · ×2 uses

```ts
export function wikiPages(nodes: readonly WikiNode[]): string[]
```

<a id="interface-wikiTree"></a>

**`wikiTree`** · `src/frontend/features/pi/repo-map/repoWiki.ts:40-58` · function · ×1 files · ×1 uses

```ts
export function wikiTree(folder: FileTreeNode): WikiNode[]
```

Pages before folders, each by label, `module-map.md` first. A page `X.md` beside a folder `X/` is that folder's own page;
folders without a page are dropped.
