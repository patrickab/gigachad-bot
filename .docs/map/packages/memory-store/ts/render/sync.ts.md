# `packages/memory-store/ts/render/sync.ts`

Makes a folder hold exactly a given set of generated pages, writing changed ones and removing leftovers.

The repository map's pages are generated files that must follow their source. The map's renderer passes the complete set of pages and this brings the owned part of the folder in line.

Consumes:
- Page texts by relative path, complete for the part of the folder they own
- The list of owned files and folders (folders end in `/`), which the caller must give

Provides:
- The lists of pages written and files removed

Invariants:
- Nothing outside the owned paths is written or removed
- All paths are checked before the disk is touched; absolute paths and `..` are refused
- A page whose bytes are unchanged is not rewritten, so its modification time stays

Facts:
- A run is not atomic; a failed one is repaired by running it again, except where a page's path collides with an existing folder or needs a folder where a file lies: pages are written before leftovers are removed, so each run fails there
- Owned folders left empty are removed, the owned folder itself included

## Directory

- [`packages/memory-store/ts/render/`](../render.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SyncResult`](#interface-SyncResult) | interface | ×2 | ×1 |  | `packages/memory-store/ts/render/sync.ts:9-15` |
| [`syncPages`](#interface-syncPages) | function | ×2 | ×1 | `pages` maps a path relative to the absolute `dir` (POSIX) to the file's whole text. An invalid path is refused before… | `packages/memory-store/ts/render/sync.ts:32-48` |
| [`SyncOptions`](#interface-SyncOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/sync.ts:17-20` |

<a id="interface-SyncResult"></a>

**`SyncResult`** · `packages/memory-store/ts/render/sync.ts:9-15` · interface · ×2 files · ×1 uses

```ts
export interface SyncResult
```

<a id="interface-syncPages"></a>

**`syncPages`** · `packages/memory-store/ts/render/sync.ts:32-48` · function · ×2 files · ×1 uses

```ts
export async function syncPages(dir: string, pages: ReadonlyMap<string, string>, { owned }: SyncOptions): Promise<SyncResult>
```

`pages` maps a path relative to the absolute `dir` (POSIX) to the file's whole text. An invalid path is refused
before anything changes; after another failure a rerun completes the sync.

<a id="interface-SyncOptions"></a>

**`SyncOptions`** · `packages/memory-store/ts/render/sync.ts:17-20` · interface · ×1 files · ×0 uses

```ts
export interface SyncOptions
```
