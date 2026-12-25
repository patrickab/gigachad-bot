# `src/frontend/lib/domain/edgeRoutingWorker.ts`

The web worker that routes connections with libavoid (WebAssembly): right-angled routes that keep clear of every card a…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)

## Imported by

- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RoutingAnswer`](#interface-RoutingAnswer) | interface | ×1 | ×1 | `routes` is null when the library cannot load or the routing failed. | `src/frontend/lib/domain/edgeRoutingWorker.ts:15` |
| [`RoutingRequest`](#interface-RoutingRequest) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRoutingWorker.ts:13` |
| [`answerRequest`](#interface-answerRequest) | function | ×0 | ×0 |  | `src/frontend/lib/domain/edgeRoutingWorker.ts:67-75` |
| [`loadLibrary`](#interface-loadLibrary) | function | ×0 | ×0 | Loads libavoid once; rejects if it cannot load. | `src/frontend/lib/domain/edgeRoutingWorker.ts:62-65` |
| [`routeEdges`](#interface-routeEdges) | function | ×0 | ×0 | Routes every connection; null when libavoid has not loaded. A connection is missing from the result when it cannot be… | `src/frontend/lib/domain/edgeRoutingWorker.ts:89-183` |

<a id="interface-RoutingAnswer"></a>

**`RoutingAnswer`** · `src/frontend/lib/domain/edgeRoutingWorker.ts:15` · interface · ×1 files · ×1 uses

```ts
export interface RoutingAnswer
```

`routes` is null when the library cannot load or the routing failed.

<a id="interface-RoutingRequest"></a>

**`RoutingRequest`** · `src/frontend/lib/domain/edgeRoutingWorker.ts:13` · interface · ×1 files · ×1 uses

```ts
export interface RoutingRequest
```

<a id="interface-answerRequest"></a>

**`answerRequest`** · `src/frontend/lib/domain/edgeRoutingWorker.ts:67-75` · function · ×0 files · ×0 uses

```ts
export async function answerRequest({ id, wasmUrl, input }: RoutingRequest): Promise<RoutingAnswer>
```

<a id="interface-loadLibrary"></a>

**`loadLibrary`** · `src/frontend/lib/domain/edgeRoutingWorker.ts:62-65` · function · ×0 files · ×0 uses

```ts
export function loadLibrary(wasmUrl: string): Promise<void>
```

Loads libavoid once; rejects if it cannot load.

<a id="interface-routeEdges"></a>

**`routeEdges`** · `src/frontend/lib/domain/edgeRoutingWorker.ts:89-183` · function · ×0 files · ×0 uses

```ts
export function routeEdges(cards: readonly RouteCard[], edges: readonly RouteEdge[], style: RoutingStyle = DEFAULT_ROUTING): Map<string, Point[]> | null
```

Routes every connection; null when libavoid has not loaded. A connection is
missing from the result when it cannot be routed, e.g. one end inside the other.
Every card is an obstacle, frames are not: all connections share one router,
which is what lets libavoid see them all and nudge them apart.
