# `packages/completion-bridge/src/omp/chunks.ts`

Turns the OMP gateway's streamed answer into plain chunk values.

The gateway streams server-sent events, while the package's contract speaks plain values; this reader sits between them and passes the values on unchanged.

Consumes:
- The gateway's stream format: one JSON value per `data:` line, keepalive comments between them, `[DONE]` only after a complete answer

Provides:
- A stream that never throws while iterated: whatever ends it early becomes one last failure value

Invariants:
- A stream that ends without `[DONE]` is reported as a failure
- An abort by the caller ends the stream without a failure

Facts:
- It relies on one JSON value fitting one line; events spread over several `data:` lines are not joined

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
