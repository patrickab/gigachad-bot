# `packages/completion-bridge/src/omp/chunks.ts`

Reads the OMP gateway's SSE answer into plain chunk values.

## Directory

- [`packages/completion-bridge/src/omp/`](../omp.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/omp/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readChunks`](#interface-readChunks) | function | ×1 | ×1 | The answer's values in order, unchanged; an abort through `signal` ends them without a failure. | `packages/completion-bridge/src/omp/chunks.ts:22-38` |

<a id="interface-readChunks"></a>

**`readChunks`** · `packages/completion-bridge/src/omp/chunks.ts:22-38` · function · ×1 files · ×1 uses

```ts
export async function* readChunks(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
): AsyncGenerator<CompletionChunk | StreamFailure>
```

The answer's values in order, unchanged; an abort through `signal` ends them without a failure.
