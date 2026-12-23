# `packages/completion-bridge/src/pi/completions.ts`

One chat completion over pi-ai, stream and non-stream.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/models.ts`](models.ts.md)
- [`packages/completion-bridge/src/pi/request.ts`](request.ts.md)
- [`packages/completion-bridge/src/pi/response.ts`](response.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runCompletion`](#interface-runCompletion) | function | ×1 | ×1 | Run one chat completion on the model the request names. | `packages/completion-bridge/src/pi/completions.ts:26-38` |

<a id="interface-runCompletion"></a>

**`runCompletion`** · `packages/completion-bridge/src/pi/completions.ts:26-38` · function · ×1 files · ×1 uses

```ts
export async function runCompletion(models: Models, request: CompletionRequest, signal: AbortSignal): Promise<CompletionResult>
```

Run one chat completion on the model the request names.
