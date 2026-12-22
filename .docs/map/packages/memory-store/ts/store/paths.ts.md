# `packages/memory-store/ts/store/paths.ts`

Path validation and resolution: segments, root, memory_stores, declared targets of reads and writes.

## Directory

- [`packages/memory-store/ts/store/`](../store.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/store/index.ts`](index.ts.md)
- [`packages/memory-store/ts/store/read.ts`](read.ts.md)
- [`packages/memory-store/ts/store/write.ts`](write.ts.md)
- [`packages/memory-store/ts/user_memory/edit.ts`](../user_memory/edit.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](../user_memory/topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveRoot`](#interface-resolveRoot) | function | ×4 | ×9 |  | `packages/memory-store/ts/store/paths.ts:42-44` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×3 | ×6 | Options of every store call. | `packages/memory-store/ts/store/paths.ts:12` |
| [`insideRoot`](#interface-insideRoot) | function | ×3 | ×6 | `path` unchanged; refuses it when symlinks take it out of the (resolved) root. | `packages/memory-store/ts/store/paths.ts:99-105` |
| [`splitPath`](#interface-splitPath) | function | ×3 | ×9 | Split a relative `/` path into validated segments; leading-dot segments cannot be addressed. | `packages/memory-store/ts/store/paths.ts:52-64` |
| [`LOCKS_DIR`](#interface-LOCKS_DIR) | constant | ×2 | ×2 |  | `packages/memory-store/ts/store/paths.ts:8` |
| [`checkDeclared`](#interface-checkDeclared) | function | ×2 | ×3 | Reads and writes reach the memory_store top level or a declared directory, never through a nested memory_store. | `packages/memory-store/ts/store/paths.ts:168-181` |
| [`defaultRoot`](#interface-defaultRoot) | function | ×2 | ×2 |  | `packages/memory-store/ts/store/paths.ts:37-40` |
| [`isBrainstorm`](#interface-isBrainstorm) | function | ×2 | ×2 | Whether the marker holds `"brainstorm": true`; a corrupt or vanished marker reads as unmarked so a listing still… | `packages/memory-store/ts/store/paths.ts:146-154` |
| [`isDocument`](#interface-isDocument) | function | ×2 | ×5 |  | `packages/memory-store/ts/store/paths.ts:156-158` |
| [`isMemoryStore`](#interface-isMemoryStore) | function | ×2 | ×3 |  | `packages/memory-store/ts/store/paths.ts:74-76` |
| [`readDirectories`](#interface-readDirectories) | function | ×2 | ×2 |  | `packages/memory-store/ts/store/paths.ts:138-143` |
| [`shown`](#interface-shown) | function | ×2 | ×11 | A value as an error message shows it: JSON, `undefined` when absent. | `packages/memory-store/ts/store/paths.ts:47-49` |
| [`storeDir`](#interface-storeDir) | function | ×2 | ×6 |  | `packages/memory-store/ts/store/paths.ts:107-113` |
| [`targetFile`](#interface-targetFile) | function | ×2 | ×3 | File of a memory (`&lt;path>.json`) or a document (`&lt;path>`, ends `.md`). | `packages/memory-store/ts/store/paths.ts:161-165` |
| [`MARKER`](#interface-MARKER) | constant | ×1 | ×1 |  | `packages/memory-store/ts/store/paths.ts:7` |
| [`isDirectory`](#interface-isDirectory) | function | ×1 | ×4 |  | `packages/memory-store/ts/store/paths.ts:70-72` |
| [`isFile`](#interface-isFile) | function | ×1 | ×1 |  | `packages/memory-store/ts/store/paths.ts:66-68` |

<a id="interface-resolveRoot"></a>

**`resolveRoot`** · `packages/memory-store/ts/store/paths.ts:42-44` · function · ×4 files · ×9 uses

```ts
export function resolveRoot(root: string | undefined): string
```

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/store/paths.ts:12` · interface · ×3 files · ×6 uses

```ts
export interface StoreOptions
```

Options of every store call.

<a id="interface-insideRoot"></a>

**`insideRoot`** · `packages/memory-store/ts/store/paths.ts:99-105` · function · ×3 files · ×6 uses

```ts
export async function insideRoot(root: string, path: string): Promise<string>
```

`path` unchanged; refuses it when symlinks take it out of the (resolved) root.

<a id="interface-splitPath"></a>

**`splitPath`** · `packages/memory-store/ts/store/paths.ts:52-64` · function · ×3 files · ×9 uses

```ts
export function splitPath(path: unknown): string[]
```

Split a relative `/` path into validated segments; leading-dot segments cannot be addressed.

<a id="interface-LOCKS_DIR"></a>

**`LOCKS_DIR`** · `packages/memory-store/ts/store/paths.ts:8` · constant · ×2 files · ×2 uses

```ts
export const LOCKS_DIR
```

<a id="interface-checkDeclared"></a>

**`checkDeclared`** · `packages/memory-store/ts/store/paths.ts:168-181` · function · ×2 files · ×3 uses

```ts
export async function checkDeclared(store: string, segments: readonly string[]): Promise<void>
```

Reads and writes reach the memory_store top level or a declared directory, never through a nested memory_store.

<a id="interface-defaultRoot"></a>

**`defaultRoot`** · `packages/memory-store/ts/store/paths.ts:37-40` · function · ×2 files · ×2 uses

```ts
export function defaultRoot(): string
```

<a id="interface-isBrainstorm"></a>

**`isBrainstorm`** · `packages/memory-store/ts/store/paths.ts:146-154` · function · ×2 files · ×2 uses

```ts
export async function isBrainstorm(store: string): Promise<boolean>
```

Whether the marker holds `"brainstorm": true`; a corrupt or vanished marker reads as unmarked so a listing still succeeds.

<a id="interface-isDocument"></a>

**`isDocument`** · `packages/memory-store/ts/store/paths.ts:156-158` · function · ×2 files · ×5 uses

```ts
export function isDocument(path: string): boolean
```

<a id="interface-isMemoryStore"></a>

**`isMemoryStore`** · `packages/memory-store/ts/store/paths.ts:74-76` · function · ×2 files · ×3 uses

```ts
export async function isMemoryStore(folder: string): Promise<boolean>
```

<a id="interface-readDirectories"></a>

**`readDirectories`** · `packages/memory-store/ts/store/paths.ts:138-143` · function · ×2 files · ×2 uses

```ts
export async function readDirectories(store: string): Promise<string[]>
```

<a id="interface-shown"></a>

**`shown`** · `packages/memory-store/ts/store/paths.ts:47-49` · function · ×2 files · ×11 uses

```ts
export function shown(value: unknown): string
```

A value as an error message shows it: JSON, `undefined` when absent.

<a id="interface-storeDir"></a>

**`storeDir`** · `packages/memory-store/ts/store/paths.ts:107-113` · function · ×2 files · ×6 uses

```ts
export async function storeDir(root: string, memoryStore: string): Promise<string>
```

<a id="interface-targetFile"></a>

**`targetFile`** · `packages/memory-store/ts/store/paths.ts:161-165` · function · ×2 files · ×3 uses

```ts
export function targetFile(store: string, segments: readonly string[]): string
```

File of a memory (`<path>.json`) or a document (`<path>`, ends `.md`).

<a id="interface-MARKER"></a>

**`MARKER`** · `packages/memory-store/ts/store/paths.ts:7` · constant · ×1 files · ×1 uses

```ts
export const MARKER
```

<a id="interface-isDirectory"></a>

**`isDirectory`** · `packages/memory-store/ts/store/paths.ts:70-72` · function · ×1 files · ×4 uses

```ts
export async function isDirectory(path: string): Promise<boolean>
```

<a id="interface-isFile"></a>

**`isFile`** · `packages/memory-store/ts/store/paths.ts:66-68` · function · ×1 files · ×1 uses

```ts
export async function isFile(path: string): Promise<boolean>
```
