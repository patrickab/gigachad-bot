# `ts/render/sync.ts`

Makes an output directory hold exactly the given rendered pages, writing only what changed.

The only code of the render that touches the output directory.

Consumes:
- ifMissing from memory-store

Provides:
- syncRenderedFiles(outDir, pages) -> {files, written, removed}
- SyncResult type

Invariants:
- Owns `<outDir>/module-map.md` (never removed) and everything under `<outDir>/map/`; nothing else is touched
- A page is written only when its bytes differ
- Files under map/ that are no page are removed, then emptied directories
- A page key outside module-map.md or map/ throws
- File-system failures reject; a rerun converges

## Directory

- [`ts/render/`](../render.md)

## Imported by

- [`ts/render/render.ts`](render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SyncResult`](#interface-SyncResult) | interface | ×1 | ×1 | What the output directory holds, wrote and removed; paths relative to it, POSIX, sorted. | `ts/render/sync.ts:19-23` |
| [`syncRenderedFiles`](#interface-syncRenderedFiles) | function | ×1 | ×1 | Sync `outDir` (absolute) to `pages`: page path relative to `outDir` (POSIX) -> the file's whole text. Every key is… | `ts/render/sync.ts:29-44` |

<a id="interface-SyncResult"></a>

**`SyncResult`** · `ts/render/sync.ts:19-23` · interface · ×1 files · ×1 uses

```ts
export interface SyncResult
```

What the output directory holds, wrote and removed; paths relative to it, POSIX, sorted.

<a id="interface-syncRenderedFiles"></a>

**`syncRenderedFiles`** · `ts/render/sync.ts:29-44` · function · ×1 files · ×1 uses

```ts
export async function syncRenderedFiles(outDir: string, pages: ReadonlyMap<string, string>): Promise<SyncResult>
```

Sync `outDir` (absolute) to `pages`: page path relative to `outDir` (POSIX) -> the file's whole text.
Every key is `module-map.md` or lies under `map/`.
