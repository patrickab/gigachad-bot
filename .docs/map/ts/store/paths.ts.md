# `ts/store/paths.ts`

Path validation and resolution: root choice, safe segments, memory_store marker, declared directories.

Resolves the store root (explicit, MEMORY_STORE_ROOT, else ~/.pi/memory_store) and refuses the real root during a test run. Validates relative paths into safe segments, keeps all targets inside the root even through symlinks, and reads the `.memory_store` marker (declared directories, brainstorm flag).

Consumes:
- ts/util.ts (MemoryStoreError)
- process.env MEMORY_STORE_ROOT and NODE_ENV
- node:fs, node:os, node:path

Provides:
- MARKER, LOCKS_DIR, StoreOptions
- defaultRoot, resolveRoot
- splitPath, shown, insideRoot, storeDir, targetFile
- isFile, isDirectory, isMemoryStore, isBrainstorm, isDocument
- readDirectories, checkDeclared

Invariants:
- With NODE_ENV=test, any root equal to the absolute real root is refused with code refused, for reads and writes alike; checked at call time
- Segments match [A-Za-z0-9._-]+ and cannot start with a dot
- A path ending in .md is a document, otherwise a memory stored as <path>.json
- Writes and reads reach only the top level or a declared directory and never through a nested memory_store
- A corrupt or vanished marker reads as non-brainstorm so listings still succeed

## Directory

- [`ts/store/`](../store.md)

## Imports

- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/store/index.ts`](index.ts.md)
- [`ts/store/read.ts`](read.ts.md)
- [`ts/store/write.ts`](write.ts.md)
- [`ts/user_memory/edit.ts`](../user_memory/edit.ts.md)
- [`ts/user_memory/topics.ts`](../user_memory/topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveRoot`](#interface-resolveRoot) | function | ×4 | ×9 |  | `ts/store/paths.ts:42-44` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×3 | ×6 | Options of every store call. | `ts/store/paths.ts:12` |
| [`insideRoot`](#interface-insideRoot) | function | ×3 | ×6 | `path` unchanged; refuses it when symlinks take it out of the (resolved) root. | `ts/store/paths.ts:99-105` |
| [`splitPath`](#interface-splitPath) | function | ×3 | ×9 | Split a relative `/` path into validated segments; leading-dot segments cannot be addressed. | `ts/store/paths.ts:52-64` |
| [`LOCKS_DIR`](#interface-LOCKS_DIR) | constant | ×2 | ×2 |  | `ts/store/paths.ts:8` |
| [`checkDeclared`](#interface-checkDeclared) | function | ×2 | ×3 | Reads and writes reach the memory_store top level or a declared directory, never through a nested memory_store. | `ts/store/paths.ts:168-181` |
| [`isBrainstorm`](#interface-isBrainstorm) | function | ×2 | ×2 | Whether the marker holds `"brainstorm": true`; a corrupt or vanished marker reads as unmarked so a listing still… | `ts/store/paths.ts:146-154` |
| [`isDocument`](#interface-isDocument) | function | ×2 | ×5 |  | `ts/store/paths.ts:156-158` |
| [`isMemoryStore`](#interface-isMemoryStore) | function | ×2 | ×3 |  | `ts/store/paths.ts:74-76` |
| [`readDirectories`](#interface-readDirectories) | function | ×2 | ×2 |  | `ts/store/paths.ts:138-143` |
| [`shown`](#interface-shown) | function | ×2 | ×11 | A value as an error message shows it: JSON, `undefined` when absent. | `ts/store/paths.ts:47-49` |
| [`storeDir`](#interface-storeDir) | function | ×2 | ×6 |  | `ts/store/paths.ts:107-113` |
| [`targetFile`](#interface-targetFile) | function | ×2 | ×3 | File of a memory (`&lt;path>.json`) or a document (`&lt;path>`, ends `.md`). | `ts/store/paths.ts:161-165` |
| [`MARKER`](#interface-MARKER) | constant | ×1 | ×1 |  | `ts/store/paths.ts:7` |
| [`defaultRoot`](#interface-defaultRoot) | function | ×1 | ×0 |  | `ts/store/paths.ts:37-40` |
| [`isDirectory`](#interface-isDirectory) | function | ×1 | ×4 |  | `ts/store/paths.ts:70-72` |
| [`isFile`](#interface-isFile) | function | ×1 | ×1 |  | `ts/store/paths.ts:66-68` |

<a id="interface-resolveRoot"></a>

**`resolveRoot`** · `ts/store/paths.ts:42-44` · function · ×4 files · ×9 uses

```ts
export function resolveRoot(root: string | undefined): string
```

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `ts/store/paths.ts:12` · interface · ×3 files · ×6 uses

```ts
export interface StoreOptions
```

Options of every store call.

<a id="interface-insideRoot"></a>

**`insideRoot`** · `ts/store/paths.ts:99-105` · function · ×3 files · ×6 uses

```ts
export async function insideRoot(root: string, path: string): Promise<string>
```

`path` unchanged; refuses it when symlinks take it out of the (resolved) root.

<a id="interface-splitPath"></a>

**`splitPath`** · `ts/store/paths.ts:52-64` · function · ×3 files · ×9 uses

```ts
export function splitPath(path: unknown): string[]
```

Split a relative `/` path into validated segments; leading-dot segments cannot be addressed.

<a id="interface-LOCKS_DIR"></a>

**`LOCKS_DIR`** · `ts/store/paths.ts:8` · constant · ×2 files · ×2 uses

```ts
export const LOCKS_DIR
```

<a id="interface-checkDeclared"></a>

**`checkDeclared`** · `ts/store/paths.ts:168-181` · function · ×2 files · ×3 uses

```ts
export async function checkDeclared(store: string, segments: readonly string[]): Promise<void>
```

Reads and writes reach the memory_store top level or a declared directory, never through a nested memory_store.

<a id="interface-isBrainstorm"></a>

**`isBrainstorm`** · `ts/store/paths.ts:146-154` · function · ×2 files · ×2 uses

```ts
export async function isBrainstorm(store: string): Promise<boolean>
```

Whether the marker holds `"brainstorm": true`; a corrupt or vanished marker reads as unmarked so a listing still succeeds.

<a id="interface-isDocument"></a>

**`isDocument`** · `ts/store/paths.ts:156-158` · function · ×2 files · ×5 uses

```ts
export function isDocument(path: string): boolean
```

<a id="interface-isMemoryStore"></a>

**`isMemoryStore`** · `ts/store/paths.ts:74-76` · function · ×2 files · ×3 uses

```ts
export async function isMemoryStore(folder: string): Promise<boolean>
```

<a id="interface-readDirectories"></a>

**`readDirectories`** · `ts/store/paths.ts:138-143` · function · ×2 files · ×2 uses

```ts
export async function readDirectories(store: string): Promise<string[]>
```

<a id="interface-shown"></a>

**`shown`** · `ts/store/paths.ts:47-49` · function · ×2 files · ×11 uses

```ts
export function shown(value: unknown): string
```

A value as an error message shows it: JSON, `undefined` when absent.

<a id="interface-storeDir"></a>

**`storeDir`** · `ts/store/paths.ts:107-113` · function · ×2 files · ×6 uses

```ts
export async function storeDir(root: string, memoryStore: string): Promise<string>
```

<a id="interface-targetFile"></a>

**`targetFile`** · `ts/store/paths.ts:161-165` · function · ×2 files · ×3 uses

```ts
export function targetFile(store: string, segments: readonly string[]): string
```

File of a memory (`<path>.json`) or a document (`<path>`, ends `.md`).

<a id="interface-MARKER"></a>

**`MARKER`** · `ts/store/paths.ts:7` · constant · ×1 files · ×1 uses

```ts
export const MARKER
```

<a id="interface-defaultRoot"></a>

**`defaultRoot`** · `ts/store/paths.ts:37-40` · function · ×1 files · ×0 uses

```ts
export function defaultRoot(): string
```

<a id="interface-isDirectory"></a>

**`isDirectory`** · `ts/store/paths.ts:70-72` · function · ×1 files · ×4 uses

```ts
export async function isDirectory(path: string): Promise<boolean>
```

<a id="interface-isFile"></a>

**`isFile`** · `ts/store/paths.ts:66-68` · function · ×1 files · ×1 uses

```ts
export async function isFile(path: string): Promise<boolean>
```
