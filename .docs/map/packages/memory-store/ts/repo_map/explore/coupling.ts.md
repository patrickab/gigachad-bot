# `packages/memory-store/ts/repo_map/explore/coupling.ts`

Reads the facts about how the folders of a repository are coupled, from which scouts look for potential to decouple:…

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CoChange`](#interface-CoChange) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:48-54` |
| [`CouplingFacts`](#interface-CouplingFacts) | interface | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:56-64` |
| [`FolderImports`](#interface-FolderImports) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:37-41` |
| [`InternalImport`](#interface-InternalImport) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:43-46` |
| [`readCouplingFacts`](#interface-readCouplingFacts) | function | ×1 | ×2 | Read the coupling facts of the working tree's files and of the history of HEAD. | `packages/memory-store/ts/repo_map/explore/coupling.ts:67-79` |
| [`FileImport`](#interface-FileImport) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/explore/coupling.ts:31-35` |

<a id="interface-CoChange"></a>

**`CoChange`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:48-54` · interface · ×1 files · ×1 uses

```ts
export interface CoChange
```

<a id="interface-CouplingFacts"></a>

**`CouplingFacts`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:56-64` · interface · ×1 files · ×6 uses

```ts
export interface CouplingFacts
```

<a id="interface-FolderImports"></a>

**`FolderImports`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:37-41` · interface · ×1 files · ×2 uses

```ts
export interface FolderImports
```

<a id="interface-InternalImport"></a>

**`InternalImport`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:43-46` · interface · ×1 files · ×1 uses

```ts
export interface InternalImport extends FileImport
```

<a id="interface-readCouplingFacts"></a>

**`readCouplingFacts`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:67-79` · function · ×1 files · ×2 uses

```ts
export async function readCouplingFacts(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<CouplingFacts>
```

Read the coupling facts of the working tree's files and of the history of HEAD.

<a id="interface-FileImport"></a>

**`FileImport`** · `packages/memory-store/ts/repo_map/explore/coupling.ts:31-35` · interface · ×0 files · ×0 uses

```ts
export interface FileImport
```
