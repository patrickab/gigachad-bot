# `packages/memory-store/ts/repo_map/notes/snapshot.ts`

One read of a repository's whole map: every file with its note, state and edges, every directory with its overview.

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](../pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](../render/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readRepository`](#interface-readRepository) | function | ×7 | ×14 | Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:24-37` |

<a id="interface-readRepository"></a>

**`readRepository`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:24-37` · function · ×7 files · ×14 uses

```ts
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot>
```

Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map.
