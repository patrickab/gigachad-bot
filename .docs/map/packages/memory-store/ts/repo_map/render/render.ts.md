# `packages/memory-store/ts/repo_map/render/render.ts`

Render a repository's map as markdown files into an output directory: `renderMap` of the contract repo-map-render.

## Directory

- [`packages/memory-store/ts/repo_map/render/`](../render.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](pages.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/render.ts`](../cli/render.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderMap`](#interface-renderMap) | function | ×2 | ×1 | Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change. | `packages/memory-store/ts/repo_map/render/render.ts:38-45` |
| [`RenderOptions`](#interface-RenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/render/render.ts:20-25` |
| [`RenderResult`](#interface-RenderResult) | interface | ×1 | ×0 | What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted. | `packages/memory-store/ts/repo_map/render/render.ts:28-35` |

<a id="interface-renderMap"></a>

**`renderMap`** · `packages/memory-store/ts/repo_map/render/render.ts:38-45` · function · ×2 files · ×1 uses

```ts
export async function renderMap(repositoryDir: string, options: RenderOptions = {}): Promise<RenderResult>
```

Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change.

<a id="interface-RenderOptions"></a>

**`RenderOptions`** · `packages/memory-store/ts/repo_map/render/render.ts:20-25` · interface · ×1 files · ×0 uses

```ts
export interface RenderOptions extends Partial<StoreOptions>
```

<a id="interface-RenderResult"></a>

**`RenderResult`** · `packages/memory-store/ts/repo_map/render/render.ts:28-35` · interface · ×1 files · ×0 uses

```ts
export interface RenderResult extends SyncResult
```

What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted.
