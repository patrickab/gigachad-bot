# `packages/memory-store/ts/repo_map/store.ts`

Finds where a repository's map is stored, remembers which repositories have one and reads its logs safely.

The map's notes live outside the repository, in one directory per repository under the memory store's root. Every read and write asks this file for that directory first. On the way it leaves a small record of the checkout's path, from which the viewer lists the known repositories.

Consumes:
- The memory store's root, its logs and its atomic file write
- Git for the repository's name and primary checkout

Provides:
- The same store for every worktree of a repository
- The list of known repositories, each with whether the recorded path still is the primary checkout of a git repository
- Log reads that report a damaged line as `store_malformed`, naming file and line
- The names of all logs under a folder of the store, which tells which paths have a note or an overview
- A failed checkout record (git or the file system refuses) still resolves the store and is answered as `recordFailure`; the command line throws with it for a directory argument, and any other caller that needs the record must check it
- The one append to a store log: it creates a missing store and reports a damaged log as `store_malformed`

Invariants:
- Resolving a store creates at most the checkout record and its directory, with the parent directories that are missing
- Only failed git calls and file-system errors count as a failed checkout record; any other error is thrown
- Every writer prepares the store before its first append
- A damaged log is reported, never repaired or rewritten by a read

State:
- `.repo-map-checkout.json` in each store directory holds the absolute path of the primary checkout; it is rewritten only when that path differs
- A record the file system refuses to read is answered as a failure and left as it is, while one that reads but is no valid JSON or lacks the path is written anew

Facts:
- Preparing takes the lock shared by all stores of the root only while the store is missing, so appends to existing stores do not wait for writers of other repositories
- An unfinished last line of a log, from a write in progress or a crash, is skipped and not reported as damage
- The leading dot of the record's name keeps it out of the memory store's own listings
- A `.repo-map/` directory inside a checkout is never used as a store
- A repository whose checkout was moved or deleted stays listed, marked as not available
- The checkout record is no memory-store store marker: a directory holding only the record becomes a store at the first append

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/file-reads.ts`](file-reads.ts.md)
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
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](module-map/test-support.ts.md)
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
| [`ResolvedStore`](#interface-ResolvedStore) | interface | ×15 | ×48 |  | `packages/memory-store/ts/repo_map/store.ts:19-24` |
| [`resolveStore`](#interface-resolveStore) | function | ×14 | ×22 | The store of the repository `repositoryDir` is in, by default named after its primary checkout; records that checkout… | `packages/memory-store/ts/repo_map/store.ts:37-42` |
| [`KnownRepository`](#interface-KnownRepository) | interface | ×10 | ×20 | A repository whose checkout is recorded in a store. | `packages/memory-store/ts/repo_map/store.ts:27-34` |
| [`listRepositories`](#interface-listRepositories) | function | ×5 | ×4 | Every known repository under the root (default memory-store's), sorted by name. | `packages/memory-store/ts/repo_map/store.ts:81-88` |
| [`appendToStoreLog`](#interface-appendToStoreLog) | function | ×3 | ×4 | `log.appendWith` on a log of `store`; throws `store_malformed` naming file and line for a damaged log and leaves it as… | `packages/memory-store/ts/repo_map/store.ts:131-139` |
| [`readStoreLog`](#interface-readStoreLog) | function | ×3 | ×3 | The items of a store log, none for a missing file; throws `store_malformed` naming file and line for a damaged one. | `packages/memory-store/ts/repo_map/store.ts:125-128` |
| [`LOG_EXTENSION`](#interface-LOG_EXTENSION) | constant | ×2 | ×2 | The extension of every log of notes and overviews. | `packages/memory-store/ts/repo_map/store.ts:15` |
| [`storeLogNames`](#interface-storeLogNames) | function | ×2 | ×2 | The names of the logs in and below `logsDirectory` of the store: their POSIX paths below it, without the extension. | `packages/memory-store/ts/repo_map/store.ts:112-122` |
| [`prepareStoreForAppend`](#interface-prepareStoreForAppend) | function | ×0 | ×0 | Create the memory-store store of `store` when it is missing. | `packages/memory-store/ts/repo_map/store.ts:106-109` |

<a id="interface-ResolvedStore"></a>

**`ResolvedStore`** · `packages/memory-store/ts/repo_map/store.ts:19-24` · interface · ×15 files · ×48 uses

```ts
export interface ResolvedStore extends StoreOptions
```

<a id="interface-resolveStore"></a>

**`resolveStore`** · `packages/memory-store/ts/repo_map/store.ts:37-42` · function · ×14 files · ×22 uses

```ts
export async function resolveStore(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<ResolvedStore>
```

The store of the repository `repositoryDir` is in, by default named after its primary checkout; records that checkout in it.

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `packages/memory-store/ts/repo_map/store.ts:27-34` · interface · ×10 files · ×20 uses

```ts
export interface KnownRepository
```

A repository whose checkout is recorded in a store.

<a id="interface-listRepositories"></a>

**`listRepositories`** · `packages/memory-store/ts/repo_map/store.ts:81-88` · function · ×5 files · ×4 uses

```ts
export async function listRepositories(options: { root?: string } = {}): Promise<KnownRepository[]>
```

Every known repository under the root (default memory-store's), sorted by name.

<a id="interface-appendToStoreLog"></a>

**`appendToStoreLog`** · `packages/memory-store/ts/repo_map/store.ts:131-139` · function · ×3 files · ×4 uses

```ts
export async function appendToStoreLog<F extends Record<string, Field>>(
  store: ResolvedStore,
  log: Log<F>,
  decide: Parameters<Log<F>["appendWith"]>[0],
  by: string,
): Promise<Action[] | null>
```

`log.appendWith` on a log of `store`; throws `store_malformed` naming file and line for a damaged log and leaves it as it is.

<a id="interface-readStoreLog"></a>

**`readStoreLog`** · `packages/memory-store/ts/repo_map/store.ts:125-128` · function · ×3 files · ×3 uses

```ts
export function readStoreLog<F extends Record<string, Field>>(log: Log<F>): Promise<Item<F>[]>
```

The items of a store log, none for a missing file; throws `store_malformed` naming file and line for a damaged one.

<a id="interface-LOG_EXTENSION"></a>

**`LOG_EXTENSION`** · `packages/memory-store/ts/repo_map/store.ts:15` · constant · ×2 files · ×2 uses

```ts
export const LOG_EXTENSION
```

The extension of every log of notes and overviews.

<a id="interface-storeLogNames"></a>

**`storeLogNames`** · `packages/memory-store/ts/repo_map/store.ts:112-122` · function · ×2 files · ×2 uses

```ts
export async function storeLogNames(store: ResolvedStore, logsDirectory: string): Promise<string[]>
```

The names of the logs in and below `logsDirectory` of the store: their POSIX paths below it, without the extension.

<a id="interface-prepareStoreForAppend"></a>

**`prepareStoreForAppend`** · `packages/memory-store/ts/repo_map/store.ts:106-109` · function · ×0 files · ×0 uses

```ts
export async function prepareStoreForAppend(store: ResolvedStore): Promise<void>
```

Create the memory-store store of `store` when it is missing.
