# `src/frontend/lib/domain/libavoidRouting.ts`

Routes diagram connections with libavoid so that they keep clear of the cards they do not join.

libavoid is a WebAssembly routing library. It is loaded once and runs in a worker, which gets the cards and connections and answers right-angled routes.

Consumes:
- The libavoid-js package and the address of its WebAssembly file
- The route input types of `edgeRouting.ts`

Provides:
- A loader that answers the routing function, and the worker's answer to one request, with no routes when routing fails

Invariants:
- Only the routing worker (and tests) import it at run time, else libavoid lands in the page bundle
- It imports only types from `edgeRouting.ts`: a worker that imports the module starting it never ends `next build`

Facts:
- The loader resolves to a function, so a vitest `beforeAll` that returns its promise would run that function as teardown: await it inside braces

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)

## Imported by

- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)
- [`src/frontend/lib/domain/edgeRoutingWorker.ts`](edgeRoutingWorker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RoutingRequest`](#interface-RoutingRequest) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/libavoidRouting.ts:9` |
| [`RoutingAnswer`](#interface-RoutingAnswer) | interface | ×1 | ×1 | `routes` is null when the library cannot load or the routing failed. | `src/frontend/lib/domain/libavoidRouting.ts:11` |
| [`answerRequest`](#interface-answerRequest) | function | ×1 | ×1 |  | `src/frontend/lib/domain/libavoidRouting.ts:71-79` |
| [`RouteEdges`](#interface-RouteEdges) | type | ×0 | ×0 | Routes all connections together. A connection that cannot be routed, e.g. with one end inside the other, is missing… | `src/frontend/lib/domain/libavoidRouting.ts:17` |
| [`loadRouting`](#interface-loadRouting) | function | ×0 | ×0 | Loads libavoid once; rejects if it cannot load. | `src/frontend/lib/domain/libavoidRouting.ts:63-69` |

<a id="interface-RoutingRequest"></a>

**`RoutingRequest`** · `src/frontend/lib/domain/libavoidRouting.ts:9` · interface · ×2 files · ×2 uses

```ts
export interface RoutingRequest
```

<a id="interface-RoutingAnswer"></a>

**`RoutingAnswer`** · `src/frontend/lib/domain/libavoidRouting.ts:11` · interface · ×1 files · ×1 uses

```ts
export interface RoutingAnswer
```

`routes` is null when the library cannot load or the routing failed.

<a id="interface-answerRequest"></a>

**`answerRequest`** · `src/frontend/lib/domain/libavoidRouting.ts:71-79` · function · ×1 files · ×1 uses

```ts
export async function answerRequest({ id, wasmUrl, input }: RoutingRequest): Promise<RoutingAnswer>
```

<a id="interface-RouteEdges"></a>

**`RouteEdges`** · `src/frontend/lib/domain/libavoidRouting.ts:17` · type · ×0 files · ×0 uses

```ts
export type RouteEdges
```

Routes all connections together. A connection that cannot be routed, e.g. with one end inside the other, is missing
from the result. Frames are no obstacles.

<a id="interface-loadRouting"></a>

**`loadRouting`** · `src/frontend/lib/domain/libavoidRouting.ts:63-69` · function · ×0 files · ×0 uses

```ts
export function loadRouting(wasmUrl: string): Promise<RouteEdges>
```

Loads libavoid once; rejects if it cannot load.
