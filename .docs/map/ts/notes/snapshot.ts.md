# `ts/notes/snapshot.ts`

Reads a repository's whole map in one call: every file with note, state and edges, every directory with its overview.

The base of the viewer, views and rendering. Each file is read and analysed once per call.

Consumes:
- readFileViewsWithHeaders (ts/notes/read.ts)
- readTree, readTreeAt (ts/module-map/tree.ts)
- latestOverviews (ts/pages/overviews.ts)
- directoryContentsOf, overviewWithReasons (ts/pages/page.ts)
- resolveStore

Provides:
- readRepository(repositoryDir, {commit?, store?, root?}) -> RepositorySnapshot

Invariants:
- Directories are the root and every folder of the tree, sorted, root first
- Stale reasons use the same rule as readPage
- Reads only; creates the checkout record and parse cache, opens only the overview logs of the tree's directories

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/module-map/tree.ts`](../module-map/tree.ts.md)
- [`ts/notes/read.ts`](read.ts.md)
- [`ts/notes/types.ts`](types.ts.md)
- [`ts/pages/overviews.ts`](../pages/overviews.ts.md)
- [`ts/pages/page.ts`](../pages/page.ts.md)
- [`ts/store.ts`](../store.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/render/render.ts`](../render/render.ts.md)
- [`ts/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readRepository`](#interface-readRepository) | function | ×4 | ×4 | Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map. | `ts/notes/snapshot.ts:24-37` |

<a id="interface-readRepository"></a>

**`readRepository`** · `ts/notes/snapshot.ts:24-37` · function · ×4 files · ×4 uses

```ts
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot>
```

Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map.
