# `packages/memory-store/ts/repo_map/store.ts`

Locates a repository's repo-map store under the memory-store root and gives the checked read of a store log.

resolveStore names the store by the primary checkout's directory and leaves a checkout record in it; readStoreLog turns memory-store's corrupt error into store_malformed.

Consumes:
- memory-store core via ts/plugin-kit.ts (Log, createMemoryStore, defaultRoot, writeAtomic, ifMissing)
- repo_map/git.ts

Provides:
- resolveStore, listRepositories, prepareStoreForAppend, readStoreLog, ResolvedStore, KnownRepository

Invariants:
- A read creates nothing but the checkout record and its directory

Facts:
- user_memory/topics.ts separately translates the same corrupt MemoryStoreError into UserMemoryError corrupt

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](notes/versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KnownRepository`](#interface-KnownRepository) | interface | ×9 | ×20 | A repository repo-map was used for: a store under the memory-store root that holds a checkout record. | `packages/memory-store/ts/repo_map/store.ts:37-44` |
| [`resolveStore`](#interface-resolveStore) | function | ×8 | ×14 | The store of the repository `repositoryDir` is in; creates nothing but the checkout record and its directory. | `packages/memory-store/ts/repo_map/store.ts:47-53` |
| [`listRepositories`](#interface-listRepositories) | function | ×5 | ×5 | Every known repository under the root (default memory-store's), sorted by name by code unit. | `packages/memory-store/ts/repo_map/store.ts:78-85` |
| [`ResolvedStore`](#interface-ResolvedStore) | interface | ×4 | ×15 |  | `packages/memory-store/ts/repo_map/store.ts:31-34` |
| [`prepareStoreForAppend`](#interface-prepareStoreForAppend) | function | ×2 | ×2 | Make `store` ready for its first append. | `packages/memory-store/ts/repo_map/store.ts:103-105` |
| [`readStoreLog`](#interface-readStoreLog) | function | ×2 | ×5 | The items of a store log after memory-store's check of every line; a missing file has none. | `packages/memory-store/ts/repo_map/store.ts:108-116` |

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `packages/memory-store/ts/repo_map/store.ts:37-44` · interface · ×9 files · ×20 uses

```ts
export interface KnownRepository
```

A repository repo-map was used for: a store under the memory-store root that holds a checkout record.

<a id="interface-resolveStore"></a>

**`resolveStore`** · `packages/memory-store/ts/repo_map/store.ts:47-53` · function · ×8 files · ×14 uses

```ts
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore>
```

The store of the repository `repositoryDir` is in; creates nothing but the checkout record and its directory.

<a id="interface-listRepositories"></a>

**`listRepositories`** · `packages/memory-store/ts/repo_map/store.ts:78-85` · function · ×5 files · ×5 uses

```ts
export async function listRepositories(options: { root?: string } = {}): Promise<KnownRepository[]>
```

Every known repository under the root (default memory-store's), sorted by name by code unit.

<a id="interface-ResolvedStore"></a>

**`ResolvedStore`** · `packages/memory-store/ts/repo_map/store.ts:31-34` · interface · ×4 files · ×15 uses

```ts
export interface ResolvedStore extends StoreOptions
```

<a id="interface-prepareStoreForAppend"></a>

**`prepareStoreForAppend`** · `packages/memory-store/ts/repo_map/store.ts:103-105` · function · ×2 files · ×2 uses

```ts
export async function prepareStoreForAppend(store: ResolvedStore): Promise<void>
```

Make `store` ready for its first append.

<a id="interface-readStoreLog"></a>

**`readStoreLog`** · `packages/memory-store/ts/repo_map/store.ts:108-116` · function · ×2 files · ×5 uses

```ts
export async function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]>
```

The items of a store log after memory-store's check of every line; a missing file has none.
