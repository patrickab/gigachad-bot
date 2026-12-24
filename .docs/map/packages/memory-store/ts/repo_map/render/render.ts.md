# `packages/memory-store/ts/repo_map/render/render.ts`

Writes a repository's map as markdown files into an output directory, by default the repository's `.docs`.

The one step that turns the stored map into documentation files: it reads the map at the working tree or a given commit, has the pages built and syncs them to disk.

Consumes:
- The map snapshot of the working tree, or of `commit` when given
- memory-store's page sync, the only code here that writes into the output directory; reading the snapshot can also write a checkout record and a parse cache into the map's store

Provides:
- An output directory matching the map, with only changed files written and obsolete pages removed
- A report of what was written and removed, plus the files that parsed with errors

Invariants:
- Only `module-map.md` and `map/` are owned: other files of the output directory are never written or removed

Facts:
- A relative output path is resolved against the repository directory, not the process's working directory
- No error is caught: a failure rejects, and running again converges
- It runs git to read the repository but changes nothing in it, and calls no model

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
| [`renderMap`](#interface-renderMap) | function | ×3 | ×2 | Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change. | `packages/memory-store/ts/repo_map/render/render.ts:38-45` |
| [`RenderResult`](#interface-RenderResult) | interface | ×2 | ×2 | What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted. | `packages/memory-store/ts/repo_map/render/render.ts:28-35` |
| [`RenderOptions`](#interface-RenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/render/render.ts:20-25` |

<a id="interface-renderMap"></a>

**`renderMap`** · `packages/memory-store/ts/repo_map/render/render.ts:38-45` · function · ×3 files · ×2 uses

```ts
export async function renderMap(repositoryDir: string, options: RenderOptions = {}): Promise<RenderResult>
```

Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change.

<a id="interface-RenderResult"></a>

**`RenderResult`** · `packages/memory-store/ts/repo_map/render/render.ts:28-35` · interface · ×2 files · ×2 uses

```ts
export interface RenderResult extends SyncResult
```

What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted.

<a id="interface-RenderOptions"></a>

**`RenderOptions`** · `packages/memory-store/ts/repo_map/render/render.ts:20-25` · interface · ×1 files · ×0 uses

```ts
export interface RenderOptions extends Partial<StoreOptions>
```
