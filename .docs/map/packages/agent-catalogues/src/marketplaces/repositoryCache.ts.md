# `packages/agent-catalogues/src/marketplaces/repositoryCache.ts`

Keeps a local copy of a GitHub repository's present state, shared by all processes that use one cache directory.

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
