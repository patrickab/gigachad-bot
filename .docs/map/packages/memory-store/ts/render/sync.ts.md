# `packages/memory-store/ts/render/sync.ts`

Make a folder hold exactly a set of rendered pages (contract markdown-sync): the one page sync of the user_memory…

## Directory

- [`packages/memory-store/ts/render/`](../render.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/user_memory/index.ts`](../user_memory/index.ts.md)
- [`packages/memory-store/ts/user_memory/pages.ts`](../user_memory/pages.ts.md)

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
