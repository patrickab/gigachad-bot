# `packages/completion-bridge/src/route.ts`

Decides which engine runs each chat completion: Anthropic models on OMP when present, all others on Pi.

It combines the two adapters into the one bridge genai-host holds, so callers never choose an engine themselves.

Consumes:
- A Pi bridge, always, and an OMP adapter only when OMP is installed with its credential store and not switched off
- The model id of the request, which comes from an unvalidated body and may be missing or no string

Provides:
- One bridge whose model catalogue, model check and quota always come from Pi

Invariants:
- The choice depends only on whether there is an OMP adapter and on the id prefix `anthropic/`: a failing OMP call is never retried on Pi, its error reaches the caller

Facts:
- A bare Anthropic model id without the provider prefix goes to Pi
- Another adapter needs a change here: only `pi` and `omp` are accepted

## Directory

- [`packages/completion-bridge/src/`](../src.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`routeCompletions`](#interface-routeCompletions) | function | ×1 | ×0 | One bridge over Pi and, when present, OMP. | `packages/completion-bridge/src/route.ts:14-28` |

<a id="interface-routeCompletions"></a>

**`routeCompletions`** · `packages/completion-bridge/src/route.ts:14-28` · function · ×1 files · ×0 uses

```ts
export function routeCompletions({ pi, omp }: { pi: CompletionBridge; omp?: Completer }): CompletionBridge
```

One bridge over Pi and, when present, OMP.
