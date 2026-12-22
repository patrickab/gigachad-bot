# `ts/render/render.ts`

Writes a repository's map as markdown files into an output directory, default `.docs`.

Composes the snapshot read, the pure page rendering and memory-store's page sync of the output directory.

Consumes:
- readRepository (ts/notes/snapshot.ts)
- renderedPagesOf (ts/render/pages.ts)
- syncPages and SyncResult (memory-store)

Provides:
- renderMap(repositoryDir, {out?, commit?, store?, root?}) -> RenderResult
- RenderOptions, RenderResult types

Invariants:
- `out` is resolved against the repository directory
- The sync always gets `owned: ["module-map.md", "map/"]`: other files of the output directory are never written or removed
- Calls no model and performs no git action; nothing is caught, so a failure rejects and a rerun converges

## Directory

- [`ts/render/`](../render.md)

## Imports

- [`ts/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`ts/render/pages.ts`](pages.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/cli/render.ts`](../cli/render.ts.md)
- [`ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderMap`](#interface-renderMap) | function | ×2 | ×1 | Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change. | `ts/render/render.ts:38-45` |
| [`RenderOptions`](#interface-RenderOptions) | interface | ×1 | ×0 |  | `ts/render/render.ts:20-25` |
| [`RenderResult`](#interface-RenderResult) | interface | ×1 | ×0 | What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted. | `ts/render/render.ts:28-35` |

<a id="interface-renderMap"></a>

**`renderMap`** · `ts/render/render.ts:38-45` · function · ×2 files · ×1 uses

```ts
export async function renderMap(repositoryDir: string, options: RenderOptions = {}): Promise<RenderResult>
```

Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change.

<a id="interface-RenderOptions"></a>

**`RenderOptions`** · `ts/render/render.ts:20-25` · interface · ×1 files · ×0 uses

```ts
export interface RenderOptions extends Partial<StoreOptions>
```

<a id="interface-RenderResult"></a>

**`RenderResult`** · `ts/render/render.ts:28-35` · interface · ×1 files · ×0 uses

```ts
export interface RenderResult extends SyncResult
```

What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted.
