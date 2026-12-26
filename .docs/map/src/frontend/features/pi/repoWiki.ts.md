# `src/frontend/features/pi/repoWiki.ts`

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

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/pi/RepoWiki.tsx`](RepoWiki.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WikiNode`](#interface-WikiNode) | interface | ×1 | ×1 | A row of the wiki: a page, or a folder with its own page when it has one. | `src/frontend/features/pi/repoWiki.ts:15-22` |
| [`docsFolderOf`](#interface-docsFolderOf) | function | ×1 | ×2 | The `.docs` folder of the mounted repository at `folder`, null when it is not mounted or has none. | `src/frontend/features/pi/repoWiki.ts:31-34` |
| [`repositoryFolder`](#interface-repositoryFolder) | function | ×1 | ×1 | The absolute folder of `repo`, a path or a repository name; null when it is neither. | `src/frontend/features/pi/repoWiki.ts:25-28` |
| [`wikiPages`](#interface-wikiPages) | function | ×1 | ×2 | Every page of the rows, depth first. | `src/frontend/features/pi/repoWiki.ts:63-65` |
| [`wikiTree`](#interface-wikiTree) | function | ×1 | ×1 | The wiki rows of `folder`'s children: its pages, then its folders, each sorted by label. | `src/frontend/features/pi/repoWiki.ts:42-60` |

<a id="interface-WikiNode"></a>

**`WikiNode`** · `src/frontend/features/pi/repoWiki.ts:15-22` · interface · ×1 files · ×1 uses

```ts
export interface WikiNode
```

A row of the wiki: a page, or a folder with its own page when it has one.

<a id="interface-docsFolderOf"></a>

**`docsFolderOf`** · `src/frontend/features/pi/repoWiki.ts:31-34` · function · ×1 files · ×2 uses

```ts
export function docsFolderOf(tree: readonly FileTreeNode[], folder: string): FileTreeNode | null
```

The `.docs` folder of the mounted repository at `folder`, null when it is not mounted or has none.

<a id="interface-repositoryFolder"></a>

**`repositoryFolder`** · `src/frontend/features/pi/repoWiki.ts:25-28` · function · ×1 files · ×1 uses

```ts
export function repositoryFolder(repo: string, repositories: readonly PiRepository[]): string | null
```

The absolute folder of `repo`, a path or a repository name; null when it is neither.

<a id="interface-wikiPages"></a>

**`wikiPages`** · `src/frontend/features/pi/repoWiki.ts:63-65` · function · ×1 files · ×2 uses

```ts
export function wikiPages(nodes: readonly WikiNode[]): string[]
```

Every page of the rows, depth first.

<a id="interface-wikiTree"></a>

**`wikiTree`** · `src/frontend/features/pi/repoWiki.ts:42-60` · function · ×1 files · ×1 uses

```ts
export function wikiTree(folder: FileTreeNode): WikiNode[]
```

The wiki rows of `folder`'s children: its pages, then its folders, each sorted by label.
