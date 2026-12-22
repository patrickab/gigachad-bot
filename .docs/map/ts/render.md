# `ts/render`

Renders a repository's map as markdown pages (module-map.md and map/...) into an output directory, default .docs

This directory turns the live map into committed markdown a newcomer can browse page by page: `module-map.md` holds the whole tree, each directory page states what the directory is for and lists its direct children with their one lines, each file page shows its note and interfaces. Page building is pure and works from one repository snapshot through the projections of ts/views; only the sync step, memory-store's page sync owning `module-map.md` and `map/`, touches the output directory, writing changed pages and removing pages that are gone. The output is deterministic and location-free (no version, time, hash, stale marker or absolute path), so an unchanged map makes no diff; the render makes no model call and no git action.

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`pages.ts`](render/pages.ts.md)   | Builds every rendered markdown page of a repository's map from one snapshot. |
| [`render.ts`](render/render.ts.md) | Writes a repository's map as markdown files into an output directory, default `.docs`. |

## Imports from

- [`ts/`](../ts.md)
- [`ts/analysis/`](analysis.md)
- [`ts/notes/`](notes.md)
- [`ts/views/`](views.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderMap`](render/render.ts.md#interface-renderMap) | function | ×2 | ×1 | Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change. | `ts/render/render.ts:38-45` |
| [`RenderOptions`](render/render.ts.md#interface-RenderOptions) | interface | ×1 | ×0 |  | `ts/render/render.ts:20-25` |
| [`RenderResult`](render/render.ts.md#interface-RenderResult) | interface | ×1 | ×0 | What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted. | `ts/render/render.ts:28-35` |

**`renderMap`** · `ts/render/render.ts:38-45` · function · ×2 files · ×1 uses

```ts
export async function renderMap(repositoryDir: string, options: RenderOptions = {}): Promise<RenderResult>
```

Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change.

**`RenderOptions`** · `ts/render/render.ts:20-25` · interface · ×1 files · ×0 uses

```ts
export interface RenderOptions extends Partial<StoreOptions>
```

**`RenderResult`** · `ts/render/render.ts:28-35` · interface · ×1 files · ×0 uses

```ts
export interface RenderResult extends SyncResult
```

What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted.
