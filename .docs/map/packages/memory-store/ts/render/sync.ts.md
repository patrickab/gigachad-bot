# `packages/memory-store/ts/render/sync.ts`

Makes a folder hold exactly a given set of generated pages, writing changed ones and removing leftovers.

The repository map's pages are generated files that must follow their source. The map's renderer passes the complete set of pages and this brings the folder in line.

Consumes:
- Page texts by relative path, complete for the part of the folder they own

Provides:
- The lists of pages written and files removed

Invariants:
- Nothing outside the owned paths is written or removed
- All paths are checked before the disk is touched; absolute paths and `..` are refused
- A page whose bytes are unchanged is not rewritten, so its modification time stays

Facts:
- Without an owned list everything under the folder counts as owned: any file that is no page is deleted
- A run is not atomic; a failed one is repaired by running it again, except where a page's path collides with an existing folder or needs a folder where a file lies: pages are written before leftovers are removed, so each run fails there
- Empty owned folders are removed, the target folder itself never

## Directory

- [`packages/memory-store/ts/render/`](../render.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SyncResult`](#interface-SyncResult) | interface | ×4 | ×2 |  | `packages/memory-store/ts/render/sync.ts:15-22` |
| [`syncPages`](#interface-syncPages) | function | ×3 | ×2 | `pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute. | `packages/memory-store/ts/render/sync.ts:38-54` |
| [`SyncOptions`](#interface-SyncOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/sync.ts:24-27` |

<a id="interface-SyncResult"></a>

**`SyncResult`** · `packages/memory-store/ts/render/sync.ts:15-22` · interface · ×4 files · ×2 uses

```ts
export interface SyncResult
```

<a id="interface-syncPages"></a>

**`syncPages`** · `packages/memory-store/ts/render/sync.ts:38-54` · function · ×3 files · ×2 uses

```ts
export async function syncPages(dir: string, pages: ReadonlyMap<string, string>, options: SyncOptions = {}): Promise<SyncResult>
```

`pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute.

<a id="interface-SyncOptions"></a>

**`SyncOptions`** · `packages/memory-store/ts/render/sync.ts:24-27` · interface · ×1 files · ×0 uses

```ts
export interface SyncOptions
```
