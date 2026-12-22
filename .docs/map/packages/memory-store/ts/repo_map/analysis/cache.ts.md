# `packages/memory-store/ts/repo_map/analysis/cache.ts`

Content-keyed parse cache of tree-sitter extractions under the store's .repo-map-cache directory.

Entries are sharded files with a per-shard and total cap; a cache directory of another format version is never read. The first open also removes the old single-file extractions.json.

Consumes:
- extract.ts extractions
- languages/unit.ts LanguageUnit

Provides:
- openExtractionCache, ExtractionCache, cacheEntryPath, cacheEntriesDirectory, CORE_EXTRACTION_VERSION, limits

Invariants:
- Bump CORE_EXTRACTION_VERSION when the generic layer changes what an extraction holds

State:
- <store>/.repo-map-cache/extractions-2/<shard>/ files

Facts:
- removeLegacyFileOnce deletes extractions.json; none exists under ~/.pi/memory_store on this machine

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](languages/unit.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](pool.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CACHE_DIRECTORY`](#interface-CACHE_DIRECTORY) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:43` |
| [`ExtractionCache`](#interface-ExtractionCache) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:65-70` |
| [`openExtractionCache`](#interface-openExtractionCache) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:72-75` |
| [`CORE_EXTRACTION_VERSION`](#interface-CORE_EXTRACTION_VERSION) | constant | ×0 | ×0 | Bump whenever the generic layer (./extract.ts) changes what an extraction holds. | `packages/memory-store/ts/repo_map/analysis/cache.ts:41` |
| [`CacheLookup`](#interface-CacheLookup) | interface | ×0 | ×0 | What a lookup found: the entry's key, and its extraction when the cache holds one. | `packages/memory-store/ts/repo_map/analysis/cache.ts:60-63` |
| [`MAX_CACHE_ENTRIES`](#interface-MAX_CACHE_ENTRIES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:55` |
| [`MAX_ENTRIES_PER_SHARD`](#interface-MAX_ENTRIES_PER_SHARD) | constant | ×0 | ×0 | Far above one shard's share of a large read (6,646 entries spread over 256 shards are 26 per shard on average), so a… | `packages/memory-store/ts/repo_map/analysis/cache.ts:54` |
| [`cacheEntriesDirectory`](#interface-cacheEntriesDirectory) | function | ×0 | ×0 | The directory holding every entry of the cache. | `packages/memory-store/ts/repo_map/analysis/cache.ts:78-80` |
| [`cacheEntryPath`](#interface-cacheEntryPath) | function | ×0 | ×0 | The file holding the entry of `content` read by `unit`, whether or not it exists. | `packages/memory-store/ts/repo_map/analysis/cache.ts:83-85` |

<a id="interface-CACHE_DIRECTORY"></a>

**`CACHE_DIRECTORY`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:43` · constant · ×1 files · ×1 uses

```ts
export const CACHE_DIRECTORY
```

<a id="interface-ExtractionCache"></a>

**`ExtractionCache`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:65-70` · interface · ×1 files · ×1 uses

```ts
export interface ExtractionCache
```

<a id="interface-openExtractionCache"></a>

**`openExtractionCache`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:72-75` · function · ×1 files · ×1 uses

```ts
export function openExtractionCache(storeDirectory: string | null): ExtractionCache
```

<a id="interface-CORE_EXTRACTION_VERSION"></a>

**`CORE_EXTRACTION_VERSION`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:41` · constant · ×0 files · ×0 uses

```ts
export const CORE_EXTRACTION_VERSION
```

Bump whenever the generic layer (./extract.ts) changes what an extraction holds.

<a id="interface-CacheLookup"></a>

**`CacheLookup`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:60-63` · interface · ×0 files · ×0 uses

```ts
export interface CacheLookup
```

What a lookup found: the entry's key, and its extraction when the cache holds one.

<a id="interface-MAX_CACHE_ENTRIES"></a>

**`MAX_CACHE_ENTRIES`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:55` · constant · ×0 files · ×0 uses

```ts
export const MAX_CACHE_ENTRIES
```

<a id="interface-MAX_ENTRIES_PER_SHARD"></a>

**`MAX_ENTRIES_PER_SHARD`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:54` · constant · ×0 files · ×0 uses

```ts
export const MAX_ENTRIES_PER_SHARD
```

Far above one shard's share of a large read (6,646 entries spread over 256 shards are 26 per shard on average),
so a few versions of a large repository, as worktrees and older commits share a store, keep each other's entries.

<a id="interface-cacheEntriesDirectory"></a>

**`cacheEntriesDirectory`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:78-80` · function · ×0 files · ×0 uses

```ts
export function cacheEntriesDirectory(storeDirectory: string): string
```

The directory holding every entry of the cache.

<a id="interface-cacheEntryPath"></a>

**`cacheEntryPath`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:83-85` · function · ×0 files · ×0 uses

```ts
export function cacheEntryPath(storeDirectory: string, content: string, unit: LanguageUnit): string
```

The file holding the entry of `content` read by `unit`, whether or not it exists.
