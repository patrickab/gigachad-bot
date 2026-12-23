# `packages/completion-bridge/src/route.ts`

Chooses the adapter of each completion: Anthropic models go to OMP when it is there, everything else to Pi.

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
