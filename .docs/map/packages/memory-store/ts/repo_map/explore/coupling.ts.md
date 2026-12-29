# `packages/memory-store/ts/repo_map/explore/coupling.ts`

Computes how a repository's folders depend on each other, from imports and from files that change together in git.

The facts are the starting point for agents that look for parts to separate. They state what is, such as import cycles across folders or imports past a folder's entry file, and leave the judgement to the agent.

Consumes:
- The repository snapshot: the files of the map, their imports and the names they offer
- The changed paths of each commit in the history of HEAD

Provides:
- Import cycles across folders, imports between folders, imports past an entry file and file pairs that change together, in a stable order

Invariants:
- Files outside the map, such as tests and deleted files, appear in no fact
- A file's folder is the directory that holds it directly

State:
- None: each call reads imports and history anew

Facts:
- Commits changing more than 30 files are left out of the pairs, counted with tests and files outside the map
- A pair needs 4 common commits that make up half of the changes of its less often changed file
- An entry file (`index.*`, `__init__.py`, `mod.rs`) counts when it offers at least one name
- A renamed file starts a new history, so its changes under the old path do not count
- The graph search is iterative because import chains can be deep

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CoChange`](#interface-CoChange) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:38-44` |
| [`CouplingFacts`](#interface-CouplingFacts) | interface | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:46-54` |
| [`FolderImports`](#interface-FolderImports) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:27-31` |
| [`InternalImport`](#interface-InternalImport) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:33-36` |
| [`readCouplingFacts`](#interface-readCouplingFacts) | function | ×1 | ×2 | Reads the facts from the working tree and the history of HEAD. Only files of the map count, so tests and deleted files… | `packages/memory-store/ts/repo_map/explore/coupling.ts:60-72` |
| [`FileImport`](#interface-FileImport) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:21-25` |

<a id="interface-CoChange"></a>

**`CoChange`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:38-44` · interface · ×1 files · ×1 uses

```ts
export interface CoChange
```

<a id="interface-CouplingFacts"></a>

**`CouplingFacts`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:46-54` · interface · ×1 files · ×6 uses

```ts
export interface CouplingFacts
```

<a id="interface-FolderImports"></a>

**`FolderImports`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:27-31` · interface · ×1 files · ×2 uses

```ts
export interface FolderImports
```

<a id="interface-InternalImport"></a>

**`InternalImport`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:33-36` · interface · ×1 files · ×1 uses

```ts
export interface InternalImport extends FileImport
```

<a id="interface-readCouplingFacts"></a>

**`readCouplingFacts`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:60-72` · function · ×1 files · ×2 uses

```ts
export async function readCouplingFacts(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<CouplingFacts>
```

Reads the facts from the working tree and the history of HEAD. Only files of the map count, so tests and deleted files
are in none; a renamed file starts a new history.

<a id="interface-FileImport"></a>

**`FileImport`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:21-25` · interface · ×0 files · ×0 uses

```ts
export interface FileImport
```
