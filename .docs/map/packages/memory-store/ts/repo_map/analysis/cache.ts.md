# `packages/memory-store/ts/repo_map/analysis/cache.ts`

On-disk cache of what parsing a source file yielded, so an unchanged file is not parsed again while its entry is kept.

Parsing a file costs milliseconds and a WebAssembly load, while a map read touches thousands of files. The analysis asks this cache first and parses only what it lacks. Each result is written as soon as it is known, so a killed read resumes near where it stopped.

Consumes:
- The version number of each language's reading rules and the installed parser package versions: both are part of an entry's key
- A repository's store directory; null switches the cache off

Provides:
- A lookup by file content and language that also answers the key the later write needs, so content is hashed once
- A write that never throws: any cache failure only costs parsing again

Invariants:
- CORE_EXTRACTION_VERSION must be bumped whenever the generic extraction changes what a result holds, else old results keep being served
- The entries directory's number must be bumped when the entry layout changes
- Entries the running analysis read or wrote are never trimmed by that analysis, so a read cannot evict its own results; another process's trim can remove them
- An entry is written to a temporary file and renamed, so a concurrent process never reads a half-written one

State:
- `<store>/.repo-map-cache/extractions-2/<first two hex digits>/<key>.json`, at most 64 files per shard, trimmed by modification time
- In memory per analysis: the files it used and the file count of each shard it wrote to

Facts:
- A shard can exceed its bound through the running analysis's own entries or other processes' writes until a later write trims it
- The key holds no path: identical content in two files of one language shares an entry
- Deleting the cache directory is always safe

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](languages/unit.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](pool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExtractionCache`](#interface-ExtractionCache) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:34-38` |
| [`openExtractionCache`](#interface-openExtractionCache) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:40-43` |
| [`CACHE_DIRECTORY`](#interface-CACHE_DIRECTORY) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:17` |
| [`CORE_EXTRACTION_VERSION`](#interface-CORE_EXTRACTION_VERSION) | constant | ×0 | ×0 | Bump whenever ./extract.ts changes what an extraction holds. | `packages/memory-store/ts/repo_map/analysis/cache.ts:15` |
| [`CacheLookup`](#interface-CacheLookup) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:29-32` |
| [`MAX_CACHE_ENTRIES`](#interface-MAX_CACHE_ENTRIES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:25` |
| [`MAX_ENTRIES_PER_SHARD`](#interface-MAX_ENTRIES_PER_SHARD) | constant | ×0 | ×0 | Generous, so that worktrees and older commits sharing a store keep each other's entries | `packages/memory-store/ts/repo_map/analysis/cache.ts:24` |
| [`cacheEntriesDirectory`](#interface-cacheEntriesDirectory) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:45-47` |
| [`cacheEntryPath`](#interface-cacheEntryPath) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:49-51` |

<a id="interface-ExtractionCache"></a>

**`ExtractionCache`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:34-38` · interface · ×1 files · ×1 uses

```ts
export interface ExtractionCache
```

<a id="interface-openExtractionCache"></a>

**`openExtractionCache`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:40-43` · function · ×1 files · ×1 uses

```ts
export function openExtractionCache(storeDirectory: string | null): ExtractionCache
```

<a id="interface-CACHE_DIRECTORY"></a>

**`CACHE_DIRECTORY`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:17` · constant · ×0 files · ×0 uses

```ts
export const CACHE_DIRECTORY
```

<a id="interface-CORE_EXTRACTION_VERSION"></a>

**`CORE_EXTRACTION_VERSION`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:15` · constant · ×0 files · ×0 uses

```ts
export const CORE_EXTRACTION_VERSION
```

Bump whenever ./extract.ts changes what an extraction holds.

<a id="interface-CacheLookup"></a>

**`CacheLookup`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:29-32` · interface · ×0 files · ×0 uses

```ts
export interface CacheLookup
```

<a id="interface-MAX_CACHE_ENTRIES"></a>

**`MAX_CACHE_ENTRIES`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:25` · constant · ×0 files · ×0 uses

```ts
export const MAX_CACHE_ENTRIES
```

<a id="interface-MAX_ENTRIES_PER_SHARD"></a>

**`MAX_ENTRIES_PER_SHARD`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:24` · constant · ×0 files · ×0 uses

```ts
export const MAX_ENTRIES_PER_SHARD
```

Generous, so that worktrees and older commits sharing a store keep each other's entries

<a id="interface-cacheEntriesDirectory"></a>

**`cacheEntriesDirectory`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:45-47` · function · ×0 files · ×0 uses

```ts
export function cacheEntriesDirectory(storeDirectory: string): string
```

<a id="interface-cacheEntryPath"></a>

**`cacheEntryPath`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:49-51` · function · ×0 files · ×0 uses

```ts
export function cacheEntryPath(storeDirectory: string, content: string, unit: LanguageUnit): string
```
