# `ts/store.ts`

Locates a repository's repo-map store, lists known repositories and gives the checked read of store logs.

Every reader and writer resolves its store here. Resolving leaves a checkout record in the store directory, which is what lets the viewer list repositories. Store logs are read through memory-store's strict read, whose damage error becomes repo-map's store_malformed.

Consumes:
- memory-store: Log, MemoryStoreError, createMemoryStore, defaultRoot, ifMissing, writeAtomic
- ts/git.ts primaryCheckoutDir and repoStoreName

Provides:
- resolveStore(repositoryDir, options) -> ResolvedStore with absolute `directory`
- listRepositories({root}) -> KnownRepository[] sorted by name
- prepareStoreForAppend, readStoreLog
- Types ResolvedStore, KnownRepository

Invariants:
- Store directory is join(root ?? defaultRoot(), store name); no file of the checkout is consulted
- The only thing a read creates is `.repo-map-checkout.json` (mode 0600, directory 0700), never rewritten when unchanged; recording failures are ignored
- readStoreLog maps MemoryStoreError `corrupt` to RepoMapError store_malformed carrying memory-store's message (file and line); any other error passes unchanged
- Line checking is memory-store's: a terminated line that is no action fails, an unterminated last line is ignored
- A repository is listed only when its record parses to a string checkoutDir; isAvailable is true only when that path is still its primary checkout

State:
- `.repo-map-checkout.json` in each store directory

## Directory

- [`ts/`](../ts.md)

## Imports

- [`ts/git.ts`](git.ts.md)
- [`ts/types.ts`](types.ts.md)

## Imported by

- [`ts/index.ts`](index.ts.md)
- [`ts/notes/guidance.ts`](notes/guidance.ts.md)
- [`ts/notes/read.ts`](notes/read.ts.md)
- [`ts/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`ts/notes/versions.ts`](notes/versions.ts.md)
- [`ts/notes/write.ts`](notes/write.ts.md)
- [`ts/pages/overviews.ts`](pages/overviews.ts.md)
- [`ts/pages/page.ts`](pages/page.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KnownRepository`](#interface-KnownRepository) | interface | ×9 | ×20 | A repository repo-map was used for: a store under the memory-store root that holds a checkout record. | `ts/store.ts:37-44` |
| [`resolveStore`](#interface-resolveStore) | function | ×8 | ×14 | The store of the repository `repositoryDir` is in; creates nothing but the checkout record and its directory. | `ts/store.ts:47-53` |
| [`listRepositories`](#interface-listRepositories) | function | ×5 | ×5 | Every known repository under the root (default memory-store's), sorted by name by code unit. | `ts/store.ts:78-85` |
| [`ResolvedStore`](#interface-ResolvedStore) | interface | ×4 | ×15 |  | `ts/store.ts:31-34` |
| [`prepareStoreForAppend`](#interface-prepareStoreForAppend) | function | ×2 | ×2 | Make `store` ready for its first append. | `ts/store.ts:103-105` |
| [`readStoreLog`](#interface-readStoreLog) | function | ×2 | ×5 | The items of a store log after memory-store's check of every line; a missing file has none. | `ts/store.ts:108-116` |

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `ts/store.ts:37-44` · interface · ×9 files · ×20 uses

```ts
export interface KnownRepository
```

A repository repo-map was used for: a store under the memory-store root that holds a checkout record.

<a id="interface-resolveStore"></a>

**`resolveStore`** · `ts/store.ts:47-53` · function · ×8 files · ×14 uses

```ts
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore>
```

The store of the repository `repositoryDir` is in; creates nothing but the checkout record and its directory.

<a id="interface-listRepositories"></a>

**`listRepositories`** · `ts/store.ts:78-85` · function · ×5 files · ×5 uses

```ts
export async function listRepositories(options: { root?: string } = {}): Promise<KnownRepository[]>
```

Every known repository under the root (default memory-store's), sorted by name by code unit.

<a id="interface-ResolvedStore"></a>

**`ResolvedStore`** · `ts/store.ts:31-34` · interface · ×4 files · ×15 uses

```ts
export interface ResolvedStore extends StoreOptions
```

<a id="interface-prepareStoreForAppend"></a>

**`prepareStoreForAppend`** · `ts/store.ts:103-105` · function · ×2 files · ×2 uses

```ts
export async function prepareStoreForAppend(store: ResolvedStore): Promise<void>
```

Make `store` ready for its first append.

<a id="interface-readStoreLog"></a>

**`readStoreLog`** · `ts/store.ts:108-116` · function · ×2 files · ×5 uses

```ts
export async function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]>
```

The items of a store log after memory-store's check of every line; a missing file has none.
