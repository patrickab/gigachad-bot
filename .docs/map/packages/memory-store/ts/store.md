# `packages/memory-store/ts/store`

Library that keeps agents' memories as files on disk: finds, checks, reads and changes them safely.

A memory store is a marked folder of memories (JSON files with a description and a list of facts), markdown documents and logs. Paths and edits come unchecked from agents or the command line, so this library refuses a path that would leave the store's root folder, and an edit, a listing or the read of a single memory or document that would reach a folder the store has not declared. Reading several paths at once, as the command line does, skips the check for declared folders.

A batch of edits first has its store checked, then runs under the one lock of the root folder. The edits are grouped by target file, and `write.ts` reads, changes and writes each file once, using the path rules of `paths.ts` and the file format of `memory.ts`. Each edit gets its own result: a bad one is reported as failed while the good ones are still written. Reading takes no lock, and a listing shows a corrupt memory as such instead of failing.

## Boundaries

- Within this library only `write.ts` writes memories and documents, always under the root's one lock; the agent factory writes a plan's `run/report.md` into its store without either; reading writes nothing
- `memory.ts` knows only the content of one file, nothing of roots, folders or locks
- Path checks, the marker format and the memory file parser stay out of the public surface in `index.ts`

## Where to change

- Add or change a kind of edit on facts or documents: `packages/memory-store/ts/store/write.ts`
- Add a field to the facts kept in a memory: `packages/memory-store/ts/store/memory.ts`, `packages/memory-store/ts/store/write.ts`
- Change where stores lie by default or which folders of a store can be reached: `packages/memory-store/ts/store/paths.ts`
- Change how listings and memories read as text: `packages/memory-store/ts/store/read.ts`

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`index.ts`](store/index.ts.md)   | Public surface of the memory store: which reading, listing and writing operations the rest of the package may use. |
| [`memory.ts`](store/memory.ts.md) | Defines the memory file format: strict parsing, stable JSON output, fact ids, timestamps and which facts are live. |
| [`paths.ts`](store/paths.ts.md)   | Decides which paths in the memory store are valid and where they lie on disk, and keeps access inside the root. |
| [`read.ts`](store/read.ts.md)     | Lists the memories, documents and logs of memory stores and reads the first two, as data or as text for agents. |
| [`write.ts`](store/write.ts.md)   | Changes memory stores: creates them and applies batches of fact and document edits under one lock. |

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/`](../ts.md)
- [`packages/memory-store/ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createMemoryStore`](store/write.ts.md#interface-createMemoryStore) | function | ×5 | ×5 | Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones. | `packages/memory-store/ts/store/write.ts:87-102` |
| [`resolveRoot`](store/paths.ts.md#interface-resolveRoot) | function | ×5 | ×5 |  | `packages/memory-store/ts/store/paths.ts:42-44` |
| [`splitPath`](store/paths.ts.md#interface-splitPath) | function | ×5 | ×4 | Split a relative `/` path into validated segments; leading-dot segments cannot be addressed. | `packages/memory-store/ts/store/paths.ts:52-64` |
| [`isMemoryStore`](store/paths.ts.md#interface-isMemoryStore) | function | ×4 | ×3 |  | `packages/memory-store/ts/store/paths.ts:74-76` |
| [`insideRoot`](store/paths.ts.md#interface-insideRoot) | function | ×3 | ×2 | `path` unchanged; refuses it when symlinks take it out of the (resolved) root. | `packages/memory-store/ts/store/paths.ts:99-105` |
| [`LOCKS_DIR`](store/paths.ts.md#interface-LOCKS_DIR) | constant | ×2 | ×1 |  | `packages/memory-store/ts/store/paths.ts:8` |
| [`StoreOptions`](store/paths.ts.md#interface-StoreOptions) | interface | ×2 | ×11 | Options of every store call. | `packages/memory-store/ts/store/paths.ts:12` |
| [`shown`](store/paths.ts.md#interface-shown) | function | ×2 | ×10 | A value as an error message shows it: JSON, `undefined` when absent. | `packages/memory-store/ts/store/paths.ts:47-49` |
| [`MemoryOpResult`](store/write.ts.md#interface-MemoryOpResult) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/write.ts | `packages/memory-store/ts/store/index.ts:9` |
| [`MemoryOpResult`](store/write.ts.md#interface-MemoryOpResult) | type | ×1 | ×1 |  | `packages/memory-store/ts/store/write.ts:41-43` |
| [`applyMemoryOps`](store/write.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/write.ts | `packages/memory-store/ts/store/index.ts:5` |
| [`applyMemoryOps`](store/write.ts.md#interface-applyMemoryOps) | function | ×1 | ×1 | One result per op, in the order of `ops`; `ops` is unvalidated input. | `packages/memory-store/ts/store/write.ts:270-278` |
| [`createMemoryStore`](store/write.ts.md#interface-createMemoryStore) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/write.ts | `packages/memory-store/ts/store/index.ts:6` |
| [`defaultRoot`](store/paths.ts.md#interface-defaultRoot) | function | ×1 | ×2 |  | `packages/memory-store/ts/store/paths.ts:37-40` |
| [`listMemories`](store/read.ts.md#interface-listMemories) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/read.ts | `packages/memory-store/ts/store/index.ts:12` |
| [`listMemories`](store/read.ts.md#interface-listMemories) | function | ×1 | ×1 |  | `packages/memory-store/ts/store/read.ts:102-141` |
| [`readMemories`](store/read.ts.md#interface-readMemories) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/read.ts | `packages/memory-store/ts/store/index.ts:13` |
| [`readMemories`](store/read.ts.md#interface-readMemories) | function | ×1 | ×1 |  | `packages/memory-store/ts/store/read.ts:220-230` |
| [`renderList`](store/read.ts.md#interface-renderList) | re-export | ×1 | ×1 | from packages/memory-store/ts/store/read.ts | `packages/memory-store/ts/store/index.ts:15` |
| [`renderList`](store/read.ts.md#interface-renderList) | function | ×1 | ×1 |  | `packages/memory-store/ts/store/read.ts:143-170` |

**`createMemoryStore`** · `packages/memory-store/ts/store/write.ts:87-102` · function · ×5 files · ×5 uses

```ts
export async function createMemoryStore(
  memoryStore: string,
  directories: readonly string[] = [],
  options: StoreOptions & { brainstorm?: true } = {},
): Promise<CreatedMemoryStore>
```

Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones.

- `brainstorm: true` marks the store in its marker; the mark is sticky, a later create without it keeps it

**`resolveRoot`** · `packages/memory-store/ts/store/paths.ts:42-44` · function · ×5 files · ×5 uses

```ts
export function resolveRoot(root: string | undefined): string
```

**`splitPath`** · `packages/memory-store/ts/store/paths.ts:52-64` · function · ×5 files · ×4 uses

```ts
export function splitPath(path: unknown): string[]
```

Split a relative `/` path into validated segments; leading-dot segments cannot be addressed.

**`isMemoryStore`** · `packages/memory-store/ts/store/paths.ts:74-76` · function · ×4 files · ×3 uses

```ts
export async function isMemoryStore(folder: string): Promise<boolean>
```

**`insideRoot`** · `packages/memory-store/ts/store/paths.ts:99-105` · function · ×3 files · ×2 uses

```ts
export async function insideRoot(root: string, path: string): Promise<string>
```

`path` unchanged; refuses it when symlinks take it out of the (resolved) root.

**`LOCKS_DIR`** · `packages/memory-store/ts/store/paths.ts:8` · constant · ×2 files · ×1 uses

```ts
export const LOCKS_DIR
```

**`StoreOptions`** · `packages/memory-store/ts/store/paths.ts:12` · interface · ×2 files · ×11 uses

```ts
export interface StoreOptions
```

Options of every store call.

**`shown`** · `packages/memory-store/ts/store/paths.ts:47-49` · function · ×2 files · ×10 uses

```ts
export function shown(value: unknown): string
```

A value as an error message shows it: JSON, `undefined` when absent.

**`MemoryOpResult`** · `packages/memory-store/ts/store/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/write.ts`](store/write.ts.md#interface-MemoryOpResult)

**`MemoryOpResult`** · `packages/memory-store/ts/store/write.ts:41-43` · type · ×1 files · ×1 uses

```ts
export type MemoryOpResult
```

**`applyMemoryOps`** · `packages/memory-store/ts/store/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/write.ts`](store/write.ts.md#interface-applyMemoryOps)

**`applyMemoryOps`** · `packages/memory-store/ts/store/write.ts:270-278` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(
  memoryStore: string,
  ops: readonly unknown[],
  options: StoreOptions = {},
): Promise<MemoryOpResult[]>
```

One result per op, in the order of `ops`; `ops` is unvalidated input.

**`createMemoryStore`** · `packages/memory-store/ts/store/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/write.ts`](store/write.ts.md#interface-createMemoryStore)

**`defaultRoot`** · `packages/memory-store/ts/store/paths.ts:37-40` · function · ×1 files · ×2 uses

```ts
export function defaultRoot(): string
```

**`listMemories`** · `packages/memory-store/ts/store/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/read.ts`](store/read.ts.md#interface-listMemories)

**`listMemories`** · `packages/memory-store/ts/store/read.ts:102-141` · function · ×1 files · ×1 uses

```ts
export async function listMemories(memoryStore = "", path = "", options: StoreOptions = {}): Promise<MemoryListing>
```

**`readMemories`** · `packages/memory-store/ts/store/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/read.ts`](store/read.ts.md#interface-readMemories)

**`readMemories`** · `packages/memory-store/ts/store/read.ts:220-230` · function · ×1 files · ×1 uses

```ts
export async function readMemories(
  memoryStore: string,
  paths: readonly string[],
  options: StoreOptions & { ids?: boolean } = {},
): Promise<string>
```

**`renderList`** · `packages/memory-store/ts/store/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/store/read.ts`](store/read.ts.md#interface-renderList)

**`renderList`** · `packages/memory-store/ts/store/read.ts:143-170` · function · ×1 files · ×1 uses

```ts
export function renderList(listing: MemoryListing): string
```
