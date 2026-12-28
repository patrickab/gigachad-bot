# `packages/memory-store/ts/repo_map/render`

Writes a repository's map as linked markdown pages, by default into its `.docs` folder.

This puts the stored map, which lives outside the repository, into documentation files people and agents can open there. A render reads the map once and builds the text of the module map and of one page per directory and file in memory. A sync then writes only the pages that changed and removes obsolete ones. An unchanged map renders to identical bytes, so the pages carry no versions, times or staleness marks. A failure is not caught; running the render again brings the folder up to date.

## Boundaries

- Owns only `module-map.md` and `map/` in the output directory: other files there are never written or removed
- Runs git to read the repository but changes nothing in it, and calls no model
- What a directory holds, its one-line summary and the order of its interface rows come from the map views; the order of children in the tree and in the contents table is set here

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`pages.ts`](render/pages.ts.md)   | Builds the text of every markdown page of a repository's rendered map: the module map, one per directory and file. |
| [`render.ts`](render/render.ts.md) | Writes a repository's map as markdown files into an output directory, by default the repository's `.docs`. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](analysis.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/pages/`](pages.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderMap`](render/render.ts.md#interface-renderMap) | function | ×3 | ×2 | Touches only the files that change. | `packages/memory-store/ts/repo_map/render/render.ts:31-38` |
| [`RenderResult`](render/render.ts.md#interface-RenderResult) | interface | ×2 | ×2 | Paths are relative to `outDir`, POSIX, sorted. | `packages/memory-store/ts/repo_map/render/render.ts:22-28` |
| [`RenderOptions`](render/render.ts.md#interface-RenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/render/render.ts:14-19` |

**`renderMap`** · `packages/memory-store/ts/repo_map/render/render.ts:31-38` · function · ×3 files · ×2 uses

```ts
export async function renderMap(repositoryDir: string, options: RenderOptions = {}): Promise<RenderResult>
```

Touches only the files that change.

**`RenderResult`** · `packages/memory-store/ts/repo_map/render/render.ts:22-28` · interface · ×2 files · ×2 uses

```ts
export interface RenderResult extends SyncResult
```

Paths are relative to `outDir`, POSIX, sorted.

**`RenderOptions`** · `packages/memory-store/ts/repo_map/render/render.ts:14-19` · interface · ×1 files · ×0 uses

```ts
export interface RenderOptions extends Partial<StoreOptions>
```
