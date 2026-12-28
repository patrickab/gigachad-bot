# `packages/agent-catalogues/src/marketplaces/repositoryCache.ts`

Keeps a local copy of a GitHub repository's present state, shared by all processes using one cache folder.

Consumes:
- Git, through the isolated runner

Provides:
- The current copy, asked for at most once an hour; while the repository does not answer, the last one serves on

Invariants:
- `<directory>/<commit>/` is a bare repository that appears whole by rename and never changes, so it is read without a lock; `state.json` is replaced whole
- Clean-up keeps the current and previous copy (a download may still read the previous one) and removes others older than an hour, so taking a copy into use renews its modification time

State:
- `state.json` and one folder per commit in the cache folder

## Directory

- [`packages/agent-catalogues/src/marketplaces/`](../marketplaces.md)

## Imports

- [`packages/agent-catalogues/src/marketplaces/git.ts`](git.ts.md)

## Imported by

- [`packages/agent-catalogues/src/marketplaces.ts`](../marketplaces.ts.md)
- [`packages/agent-catalogues/src/marketplaces/marketplace.ts`](marketplace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Snapshot`](#interface-Snapshot) | type | ×2 | ×3 |  | `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:22` |
| [`repositoryCache`](#interface-repositoryCache) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:29-93` |
| [`RepositoryCache`](#interface-RepositoryCache) | type | ×0 | ×0 |  | `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:24-27` |

<a id="interface-Snapshot"></a>

**`Snapshot`** · `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:22` · type · ×2 files · ×3 uses

```ts
export type Snapshot
```

<a id="interface-repositoryCache"></a>

**`repositoryCache`** · `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:29-93` · function · ×1 files · ×1 uses

```ts
export function repositoryCache({ url, directory }: { url: string; directory: string }): RepositoryCache
```

<a id="interface-RepositoryCache"></a>

**`RepositoryCache`** · `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:24-27` · type · ×0 files · ×0 uses

```ts
export type RepositoryCache
```
