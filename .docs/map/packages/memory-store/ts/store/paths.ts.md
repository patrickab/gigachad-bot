# `packages/memory-store/ts/store/paths.ts`

Decides which paths in the memory store are valid and where they lie on disk, and keeps access inside the root.

Every read and write names its target by a relative path that comes from the caller: an agent, a command line or another package. This file turns such a path into a file, refusing anything that would escape the store root, and holds the check that refuses undeclared folders.

Consumes:
- `MEMORY_STORE_ROOT` for the default root, else `~/.pi/memory_store`
- The `.memory_store` marker: a JSON object with a `directories` list and an optional `brainstorm` mark

Provides:
- Path validation, root resolution and symlink containment for the store and the package's plugins

Invariants:
- No segment may start with a dot, so markers and the lock folder cannot be addressed
- A path that symlinks take out of the resolved root is refused, dangling links included
- Edits and single reads reach below a store's top level only through declared directories, never through a nested store; reading several paths at once skips this check, and a listing checks only the first segment

Facts:
- With `NODE_ENV=test` the real root is refused: a test must pass its own root
- A path ending in `.md` is a document; every other path is a memory and gets `.json` appended
- The brainstorm check treats a corrupt or missing marker as unmarked so listings still succeed; reading the declared directories throws instead

## Directory

- [`packages/memory-store/ts/store/`](../store.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/store/index.ts`](index.ts.md)
- [`packages/memory-store/ts/store/read.ts`](read.ts.md)
- [`packages/memory-store/ts/store/write.ts`](write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveRoot`](#interface-resolveRoot) | function | ×7 | ×11 |  | `packages/memory-store/ts/store/paths.ts:41-43` |
| [`splitPath`](#interface-splitPath) | function | ×7 | ×11 | Split a relative `/` path into validated segments; leading-dot segments cannot be addressed. | `packages/memory-store/ts/store/paths.ts:51-63` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×6 | ×36 |  | `packages/memory-store/ts/store/paths.ts:11` |
| [`insideRoot`](#interface-insideRoot) | function | ×5 | ×7 | `path` unchanged; throws invalid_path when symlinks take it out of the root. | `packages/memory-store/ts/store/paths.ts:98-104` |
| [`isMemoryStore`](#interface-isMemoryStore) | function | ×5 | ×5 |  | `packages/memory-store/ts/store/paths.ts:73-75` |
| [`LOCKS_DIR`](#interface-LOCKS_DIR) | constant | ×3 | ×2 |  | `packages/memory-store/ts/store/paths.ts:8` |
| [`shown`](#interface-shown) | function | ×3 | ×11 | A value as an error message shows it: JSON, `undefined` when absent. | `packages/memory-store/ts/store/paths.ts:46-48` |
| [`checkDeclared`](#interface-checkDeclared) | function | ×2 | ×2 | Throws undeclared_directory unless the path stays in the store's top level or a declared directory of its own. | `packages/memory-store/ts/store/paths.ts:166-179` |
| [`defaultRoot`](#interface-defaultRoot) | function | ×2 | ×2 |  | `packages/memory-store/ts/store/paths.ts:36-39` |
| [`isBrainstorm`](#interface-isBrainstorm) | function | ×2 | ×2 | A corrupt or vanished marker reads as unmarked, so a listing still succeeds. | `packages/memory-store/ts/store/paths.ts:144-152` |
| [`isDocument`](#interface-isDocument) | function | ×2 | ×4 |  | `packages/memory-store/ts/store/paths.ts:154-156` |
| [`readDirectories`](#interface-readDirectories) | function | ×2 | ×2 |  | `packages/memory-store/ts/store/paths.ts:136-141` |
| [`storeDir`](#interface-storeDir) | function | ×2 | ×5 |  | `packages/memory-store/ts/store/paths.ts:106-112` |
| [`targetFile`](#interface-targetFile) | function | ×2 | ×3 | File of a memory (`&lt;path>.json`) or a document (`&lt;path>`, ends `.md`). | `packages/memory-store/ts/store/paths.ts:159-163` |
| [`MARKER`](#interface-MARKER) | constant | ×1 | ×1 |  | `packages/memory-store/ts/store/paths.ts:7` |
| [`isDirectory`](#interface-isDirectory) | function | ×1 | ×4 |  | `packages/memory-store/ts/store/paths.ts:69-71` |
| [`isFile`](#interface-isFile) | function | ×1 | ×1 |  | `packages/memory-store/ts/store/paths.ts:65-67` |

<a id="interface-resolveRoot"></a>

**`resolveRoot`** · `packages/memory-store/ts/store/paths.ts:41-43` · function · ×7 files · ×11 uses

```ts
export function resolveRoot(root: string | undefined): string
```

<a id="interface-splitPath"></a>

**`splitPath`** · `packages/memory-store/ts/store/paths.ts:51-63` · function · ×7 files · ×11 uses

```ts
export function splitPath(path: unknown): string[]
```

Split a relative `/` path into validated segments; leading-dot segments cannot be addressed.

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/store/paths.ts:11` · interface · ×6 files · ×36 uses

```ts
export interface StoreOptions
```

<a id="interface-insideRoot"></a>

**`insideRoot`** · `packages/memory-store/ts/store/paths.ts:98-104` · function · ×5 files · ×7 uses

```ts
export async function insideRoot(root: string, path: string): Promise<string>
```

`path` unchanged; throws invalid_path when symlinks take it out of the root.

<a id="interface-isMemoryStore"></a>

**`isMemoryStore`** · `packages/memory-store/ts/store/paths.ts:73-75` · function · ×5 files · ×5 uses

```ts
export async function isMemoryStore(folder: string): Promise<boolean>
```

<a id="interface-LOCKS_DIR"></a>

**`LOCKS_DIR`** · `packages/memory-store/ts/store/paths.ts:8` · constant · ×3 files · ×2 uses

```ts
export const LOCKS_DIR
```

<a id="interface-shown"></a>

**`shown`** · `packages/memory-store/ts/store/paths.ts:46-48` · function · ×3 files · ×11 uses

```ts
export function shown(value: unknown): string
```

A value as an error message shows it: JSON, `undefined` when absent.

<a id="interface-checkDeclared"></a>

**`checkDeclared`** · `packages/memory-store/ts/store/paths.ts:166-179` · function · ×2 files · ×2 uses

```ts
export async function checkDeclared(store: string, segments: readonly string[]): Promise<void>
```

Throws undeclared_directory unless the path stays in the store's top level or a declared directory of its own.

<a id="interface-defaultRoot"></a>

**`defaultRoot`** · `packages/memory-store/ts/store/paths.ts:36-39` · function · ×2 files · ×2 uses

```ts
export function defaultRoot(): string
```

<a id="interface-isBrainstorm"></a>

**`isBrainstorm`** · `packages/memory-store/ts/store/paths.ts:144-152` · function · ×2 files · ×2 uses

```ts
export async function isBrainstorm(store: string): Promise<boolean>
```

A corrupt or vanished marker reads as unmarked, so a listing still succeeds.

<a id="interface-isDocument"></a>

**`isDocument`** · `packages/memory-store/ts/store/paths.ts:154-156` · function · ×2 files · ×4 uses

```ts
export function isDocument(path: string): boolean
```

<a id="interface-readDirectories"></a>

**`readDirectories`** · `packages/memory-store/ts/store/paths.ts:136-141` · function · ×2 files · ×2 uses

```ts
export async function readDirectories(store: string): Promise<string[]>
```

<a id="interface-storeDir"></a>

**`storeDir`** · `packages/memory-store/ts/store/paths.ts:106-112` · function · ×2 files · ×5 uses

```ts
export async function storeDir(root: string, memoryStore: string): Promise<string>
```

<a id="interface-targetFile"></a>

**`targetFile`** · `packages/memory-store/ts/store/paths.ts:159-163` · function · ×2 files · ×3 uses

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

**`isDirectory`** · `packages/memory-store/ts/store/paths.ts:69-71` · function · ×1 files · ×4 uses

```ts
export async function isDirectory(path: string): Promise<boolean>
```

<a id="interface-isFile"></a>

**`isFile`** · `packages/memory-store/ts/store/paths.ts:65-67` · function · ×1 files · ×1 uses

```ts
export async function isFile(path: string): Promise<boolean>
```
