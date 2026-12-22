# `ts/render/sync.ts`

Make a folder hold exactly a set of rendered pages (contract markdown-sync): the one page sync of the user_memory…

## Directory

- [`ts/render/`](../render.md)

## Imports

- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/user_memory/index.ts`](../user_memory/index.ts.md)
- [`ts/user_memory/pages.ts`](../user_memory/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SyncResult`](#interface-SyncResult) | interface | ×3 | ×1 |  | `ts/render/sync.ts:15-22` |
| [`syncPages`](#interface-syncPages) | function | ×2 | ×1 | `pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute. | `ts/render/sync.ts:38-54` |
| [`SyncOptions`](#interface-SyncOptions) | interface | ×1 | ×0 |  | `ts/render/sync.ts:24-27` |

<a id="interface-SyncResult"></a>

**`SyncResult`** · `ts/render/sync.ts:15-22` · interface · ×3 files · ×1 uses

```ts
export interface SyncResult
```

<a id="interface-syncPages"></a>

**`syncPages`** · `ts/render/sync.ts:38-54` · function · ×2 files · ×1 uses

```ts
export async function syncPages(dir: string, pages: ReadonlyMap<string, string>, options: SyncOptions = {}): Promise<SyncResult>
```

`pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute.

<a id="interface-SyncOptions"></a>

**`SyncOptions`** · `ts/render/sync.ts:24-27` · interface · ×1 files · ×0 uses

```ts
export interface SyncOptions
```
