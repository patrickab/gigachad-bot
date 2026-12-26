# `packages/memory-store/ts/repo_map/store.ts`

Finds where a repository's map is stored, remembers which repositories have one and reads its logs safely.

The map's notes live outside the repository, in one directory per repository under the memory store's root. Every read and write asks this file for that directory first. On the way it leaves a small record of the checkout's path, from which the viewer lists the known repositories.

Consumes:
- The memory store's root, its logs and its atomic file write
- Git for the repository's name and primary checkout

Provides:
- The same store for every worktree of a repository
- The list of known repositories, each with whether its checkout still exists
- Log reads that report a damaged line as `store_malformed`, naming file and line

Invariants:
- Resolving a store creates at most the checkout record and its directory, with the parent directories that are missing
- A failure to write the checkout record never changes the answer or makes resolving fail; the viewer, `render` and `affected-tests` commands then refuse a repository given as a directory when it is not on the list of known ones
- Every writer prepares the store before its first append
- A damaged log is reported, never repaired or rewritten by a read

State:
- `.repo-map-checkout.json` in each store directory holds the absolute path of the primary checkout; it is rewritten only when that path changes or the record cannot be read

Facts:
- Preparing takes the lock shared by all stores of the root only while the store is missing, so appends to existing stores do not wait for writers of other repositories
- An unfinished last line of a log, from a write in progress or a crash, is skipped and not reported as damage
- The leading dot of the record's name keeps it out of the memory store's own listings
- A `.repo-map/` directory inside a checkout is never used as a store
- A repository whose checkout was moved or deleted stays listed, marked as not available

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explore/explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](explore/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](notes/kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](notes/versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/job-log.ts`](scouting/job-log.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ResolvedStore`](#interface-ResolvedStore) | interface | ×16 | ×52 |  | `packages/memory-store/ts/repo_map/store.ts:33-36` |
| [`resolveStore`](#interface-resolveStore) | function | ×14 | ×24 | The store of the repository `repositoryDir` is in; creates nothing but the checkout record and its directory. | `packages/memory-store/ts/repo_map/store.ts:49-55` |
| [`KnownRepository`](#interface-KnownRepository) | interface | ×10 | ×21 | A repository repo-map was used for: a store under the memory-store root that holds a checkout record. | `packages/memory-store/ts/repo_map/store.ts:39-46` |
| [`listRepositories`](#interface-listRepositories) | function | ×5 | ×5 | Every known repository under the root (default memory-store's), sorted by name by code unit. | `packages/memory-store/ts/repo_map/store.ts:80-87` |
| [`prepareStoreForAppend`](#interface-prepareStoreForAppend) | function | ×3 | ×3 | Make `store` ready for its first append. | `packages/memory-store/ts/repo_map/store.ts:105-108` |
| [`readStoreLog`](#interface-readStoreLog) | function | ×3 | ×7 | The items of a store log after memory-store's check of every line; a missing file has none. | `packages/memory-store/ts/repo_map/store.ts:111-119` |

<a id="interface-ResolvedStore"></a>

**`ResolvedStore`** · `packages/memory-store/ts/repo_map/store.ts:33-36` · interface · ×16 files · ×52 uses

```ts
export interface ResolvedStore extends StoreOptions
```

<a id="interface-resolveStore"></a>

**`resolveStore`** · `packages/memory-store/ts/repo_map/store.ts:49-55` · function · ×14 files · ×24 uses

```ts
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore>
```

The store of the repository `repositoryDir` is in; creates nothing but the checkout record and its directory.

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `packages/memory-store/ts/repo_map/store.ts:39-46` · interface · ×10 files · ×21 uses

```ts
export interface KnownRepository
```

A repository repo-map was used for: a store under the memory-store root that holds a checkout record.

<a id="interface-listRepositories"></a>

**`listRepositories`** · `packages/memory-store/ts/repo_map/store.ts:80-87` · function · ×5 files · ×5 uses

```ts
export async function listRepositories(options: { root?: string } = {}): Promise<KnownRepository[]>
```

Every known repository under the root (default memory-store's), sorted by name by code unit.

<a id="interface-prepareStoreForAppend"></a>

**`prepareStoreForAppend`** · `packages/memory-store/ts/repo_map/store.ts:105-108` · function · ×3 files · ×3 uses

```ts
export async function prepareStoreForAppend(store: ResolvedStore): Promise<void>
```

Make `store` ready for its first append.

<a id="interface-readStoreLog"></a>

**`readStoreLog`** · `packages/memory-store/ts/repo_map/store.ts:111-119` · function · ×3 files · ×7 uses

```ts
export async function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]>
```

The items of a store log after memory-store's check of every line; a missing file has none.
