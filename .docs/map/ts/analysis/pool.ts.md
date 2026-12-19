# `ts/analysis/pool.ts`

Extraction of a read's files on worker threads (contract parallel-parse): the files the parse cache lacks are extracted…

## Directory

- [`ts/analysis/`](../analysis.md)

## Imports

- [`ts/analysis/cache.ts`](cache.ts.md)
- [`ts/analysis/extract.ts`](extract.ts.md)
- [`ts/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/analysis/index.ts`](index.ts.md)
- [`ts/analysis/worker.ts`](worker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExtractionRequest`](#interface-ExtractionRequest) | interface | ×1 | ×1 |  | `ts/analysis/pool.ts:49-53` |
| [`extractAll`](#interface-extractAll) | function | ×1 | ×1 | The extraction of each request by path: from the cache where it holds one, else extracted and written to it. | `ts/analysis/pool.ts:78-99` |
| [`serveExtractions`](#interface-serveExtractions) | function | ×1 | ×1 | Serve extraction requests in the order they arrive; the worker entry's whole work. | `ts/analysis/pool.ts:102-108` |
| [`FILES_HELD_PER_WORKER`](#interface-FILES_HELD_PER_WORKER) | constant | ×0 | ×0 |  | `ts/analysis/pool.ts:45` |
| [`MIN_FILES_FOR_WORKERS`](#interface-MIN_FILES_FOR_WORKERS) | constant | ×0 | ×0 | The fewest files to extract for which a call starts workers: `MIN_WORKER_COUNT` of them. | `ts/analysis/pool.ts:44` |
| [`WORKERS_SETTING`](#interface-WORKERS_SETTING) | constant | ×0 | ×0 |  | `ts/analysis/pool.ts:37` |
| [`workerCountFor`](#interface-workerCountFor) | function | ×0 | ×0 | The workers a call with `fileCount` files to extract starts: the worker count rule of the header. | `ts/analysis/pool.ts:133-137` |
| [`workerLimitOf`](#interface-workerLimitOf) | function | ×0 | ×0 | The largest worker count the setting's `value` allows on a host of `coreCount` cores. | `ts/analysis/pool.ts:124-130` |

<a id="interface-ExtractionRequest"></a>

**`ExtractionRequest`** · `ts/analysis/pool.ts:49-53` · interface · ×1 files · ×1 uses

```ts
export interface ExtractionRequest
```

<a id="interface-extractAll"></a>

**`extractAll`** · `ts/analysis/pool.ts:78-99` · function · ×1 files · ×1 uses

```ts
export async function extractAll(
  requests: readonly ExtractionRequest[],
  cache: ExtractionCache,
  workerEntry: URL = WORKER_ENTRY,
): Promise<Map<string, Extraction>>
```

The extraction of each request by path: from the cache where it holds one, else extracted and written to it.

`workerEntry` is the module each worker runs; tests pass a fixture.

<a id="interface-serveExtractions"></a>

**`serveExtractions`** · `ts/analysis/pool.ts:102-108` · function · ×1 files · ×1 uses

```ts
export function serveExtractions(extractFile: (path: string, content: string) => Promise<Extraction>): void
```

Serve extraction requests in the order they arrive; the worker entry's whole work.

<a id="interface-FILES_HELD_PER_WORKER"></a>

**`FILES_HELD_PER_WORKER`** · `ts/analysis/pool.ts:45` · constant · ×0 files · ×0 uses

```ts
export const FILES_HELD_PER_WORKER
```

<a id="interface-MIN_FILES_FOR_WORKERS"></a>

**`MIN_FILES_FOR_WORKERS`** · `ts/analysis/pool.ts:44` · constant · ×0 files · ×0 uses

```ts
export const MIN_FILES_FOR_WORKERS
```

The fewest files to extract for which a call starts workers: `MIN_WORKER_COUNT` of them.

<a id="interface-WORKERS_SETTING"></a>

**`WORKERS_SETTING`** · `ts/analysis/pool.ts:37` · constant · ×0 files · ×0 uses

```ts
export const WORKERS_SETTING
```

<a id="interface-workerCountFor"></a>

**`workerCountFor`** · `ts/analysis/pool.ts:133-137` · function · ×0 files · ×0 uses

```ts
export function workerCountFor(fileCount: number, workerLimit: number): number
```

The workers a call with `fileCount` files to extract starts: the worker count rule of the header.

<a id="interface-workerLimitOf"></a>

**`workerLimitOf`** · `ts/analysis/pool.ts:124-130` · function · ×0 files · ×0 uses

```ts
export function workerLimitOf(value: string | undefined, coreCount: number): number
```

The largest worker count the setting's `value` allows on a host of `coreCount` cores.
