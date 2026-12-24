# `packages/completion-bridge/src/pi/completions.ts`

Runs one chat completion, streamed or whole, through Pi's model library.

It is the core step of the Pi adapter: it looks up the model, translates the request, calls the provider and translates the answer back into the package's contract.

Consumes:
- A pi-ai model collection with Pi's logins, the request and the abort signal that cancels the upstream call

Provides:
- A completion or a stream; early upstream failures reject with their HTTP status

Invariants:
- The first event of a stream is read before the stream is returned, so that a refused request rejects instead of becoming a broken stream

Facts:
- pi-ai reports an upstream HTTP failure only as text of the form `<status> <body>`: the status is parsed from it, and anything else becomes 502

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
