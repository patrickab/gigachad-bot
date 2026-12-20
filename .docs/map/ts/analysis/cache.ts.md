# `ts/analysis/cache.ts`

Disk cache of per-file parse extractions, keyed by content, so unchanged files are not parsed again.

One small file per entry in 256 shard directories under the store directory, so a lookup reads only its own entry and each new extraction is on disk as soon as it is back. It is never a source of truth: a missing, damaged or foreign entry is a miss.

Consumes:
- Extraction shape of ts/analysis/extract.ts
- packageVersions of ts/analysis/grammars.ts
- LanguageUnit of ts/analysis/languages/unit.ts

Provides:
- openExtractionCache(storeDirectory | null) -> ExtractionCache: get(content, unit) answers {key, extraction?}; put(key, extraction) writes the entry at once
- cacheEntryPath(store, content, unit): the entry's file; cacheEntriesDirectory(store): the directory of all entries
- CORE_EXTRACTION_VERSION, CACHE_DIRECTORY, MAX_ENTRIES_PER_SHARD (64), MAX_CACHE_ENTRIES (16,384)

Invariants:
- Key is sha256 over runtime and grammar package versions, core extraction version, unit id, grammar, unit version and content; computed once per file, in get, and passed back to put
- CORE_EXTRACTION_VERSION must be bumped whenever ts/analysis/extract.ts changes what an extraction holds
- An entry is written to a temp file and renamed; any failing read, write, touch or trim is ignored and never fails an analysis
- Only the calling thread writes entries; a SIGKILL loses at most the extractions in progress (one on the calling thread, else 4 per parse worker) and leaves at most one temp file
- A shard is listed once per cache instance and then counted in memory; it is listed and trimmed by modification time (oldest first) only when a write takes it above 64 and it holds files this analysis did not use
- Files the running analysis read or wrote are never trimmed, so a shard may exceed 64 by them and by other processes' writes since it was counted
- A hit touches the entry's modification time: that is the recency the bound uses
- A null storeDirectory reads and writes nothing

State:
- `<store>/.repo-map-cache/extractions-2/<first 2 hex of key>/<key>.json`; the former `extractions.json` is removed at the first write
- Per cache instance: the entry files used, and per shard written to its file count and how many of those files the analysis did not use

Facts:
- Measured single-threaded (bun 1.4.5, tmpfs, 3 KB entry): key 0.02 ms, put 0.01 ms per file
- On a cold parallel read of gigachad-t3code the calling thread spends about 1.5 s of CPU in all, of 8 s wall; a wall-clock CPU profile attributes its idle and blocked time to whatever frame is on top (put, writeFileSync), so it overstates the cache

## Directory

- [`ts/analysis/`](../analysis.md)

## Imports

- [`ts/analysis/extract.ts`](extract.ts.md)
- [`ts/analysis/grammars.ts`](grammars.ts.md)
- [`ts/analysis/languages/unit.ts`](languages/unit.ts.md)

## Imported by

- [`ts/analysis/index.ts`](index.ts.md)
- [`ts/analysis/pool.ts`](pool.ts.md)
- [`ts/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CACHE_DIRECTORY`](#interface-CACHE_DIRECTORY) | constant | ×1 | ×1 |  | `ts/analysis/cache.ts:43` |
| [`ExtractionCache`](#interface-ExtractionCache) | interface | ×1 | ×1 |  | `ts/analysis/cache.ts:65-70` |
| [`openExtractionCache`](#interface-openExtractionCache) | function | ×1 | ×1 |  | `ts/analysis/cache.ts:72-75` |
| [`CORE_EXTRACTION_VERSION`](#interface-CORE_EXTRACTION_VERSION) | constant | ×0 | ×0 | Bump whenever the generic layer (./extract.ts) changes what an extraction holds. | `ts/analysis/cache.ts:41` |
| [`CacheLookup`](#interface-CacheLookup) | interface | ×0 | ×0 | What a lookup found: the entry's key, and its extraction when the cache holds one. | `ts/analysis/cache.ts:60-63` |
| [`MAX_CACHE_ENTRIES`](#interface-MAX_CACHE_ENTRIES) | constant | ×0 | ×0 |  | `ts/analysis/cache.ts:55` |
| [`MAX_ENTRIES_PER_SHARD`](#interface-MAX_ENTRIES_PER_SHARD) | constant | ×0 | ×0 | Far above one shard's share of a large read (6,646 entries spread over 256 shards are 26 per shard on average), so a… | `ts/analysis/cache.ts:54` |
| [`cacheEntriesDirectory`](#interface-cacheEntriesDirectory) | function | ×0 | ×0 | The directory holding every entry of the cache. | `ts/analysis/cache.ts:78-80` |
| [`cacheEntryPath`](#interface-cacheEntryPath) | function | ×0 | ×0 | The file holding the entry of `content` read by `unit`, whether or not it exists. | `ts/analysis/cache.ts:83-85` |

<a id="interface-CACHE_DIRECTORY"></a>

**`CACHE_DIRECTORY`** · `ts/analysis/cache.ts:43` · constant · ×1 files · ×1 uses

```ts
export const CACHE_DIRECTORY
```

<a id="interface-ExtractionCache"></a>

**`ExtractionCache`** · `ts/analysis/cache.ts:65-70` · interface · ×1 files · ×1 uses

```ts
export interface ExtractionCache
```

<a id="interface-openExtractionCache"></a>

**`openExtractionCache`** · `ts/analysis/cache.ts:72-75` · function · ×1 files · ×1 uses

```ts
export function openExtractionCache(storeDirectory: string | null): ExtractionCache
```

<a id="interface-CORE_EXTRACTION_VERSION"></a>

**`CORE_EXTRACTION_VERSION`** · `ts/analysis/cache.ts:41` · constant · ×0 files · ×0 uses

```ts
export const CORE_EXTRACTION_VERSION
```

Bump whenever the generic layer (./extract.ts) changes what an extraction holds.

<a id="interface-CacheLookup"></a>

**`CacheLookup`** · `ts/analysis/cache.ts:60-63` · interface · ×0 files · ×0 uses

```ts
export interface CacheLookup
```

What a lookup found: the entry's key, and its extraction when the cache holds one.

<a id="interface-MAX_CACHE_ENTRIES"></a>

**`MAX_CACHE_ENTRIES`** · `ts/analysis/cache.ts:55` · constant · ×0 files · ×0 uses

```ts
export const MAX_CACHE_ENTRIES
```

<a id="interface-MAX_ENTRIES_PER_SHARD"></a>

**`MAX_ENTRIES_PER_SHARD`** · `ts/analysis/cache.ts:54` · constant · ×0 files · ×0 uses

```ts
export const MAX_ENTRIES_PER_SHARD
```

Far above one shard's share of a large read (6,646 entries spread over 256 shards are 26 per shard on average),
so a few versions of a large repository, as worktrees and older commits share a store, keep each other's entries.

<a id="interface-cacheEntriesDirectory"></a>

**`cacheEntriesDirectory`** · `ts/analysis/cache.ts:78-80` · function · ×0 files · ×0 uses

```ts
export function cacheEntriesDirectory(storeDirectory: string): string
```

The directory holding every entry of the cache.

<a id="interface-cacheEntryPath"></a>

**`cacheEntryPath`** · `ts/analysis/cache.ts:83-85` · function · ×0 files · ×0 uses

```ts
export function cacheEntryPath(storeDirectory: string, content: string, unit: LanguageUnit): string
```

The file holding the entry of `content` read by `unit`, whether or not it exists.
