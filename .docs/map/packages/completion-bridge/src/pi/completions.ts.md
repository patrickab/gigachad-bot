# `packages/completion-bridge/src/pi/completions.ts`

Runs one chat completion, streamed or whole, through Pi's model library.

It is the core step of the Pi adapter: it looks up the model, translates the request, calls the provider and translates the answer back into the package's contract.

Consumes:
- A pi-ai model collection with Pi's logins, the request and the abort signal that cancels the upstream call
- The wording of pi-ai's error texts, the only place where it reports an upstream HTTP status

Provides:
- A completion or a stream; early upstream failures reject with the provider's HTTP status where the error text starts with it or is a JSON body with it in `error.code`, else 502

Invariants:
- The first event of a stream is read before the stream is returned, so that a refused request rejects instead of becoming a broken stream
- The leading status match is anchored at the start of the error text and limited to 4xx and 5xx, so that a number inside a text is not taken for a status
- A JSON body's `error.code` counts as a status only when the whole text parses as JSON and the code is an integer from 400 to 599

Facts:
- Three wordings lead with a status: `<status> <text>` (SDK messages, Anthropic's among them), `<status>: <body>` (OpenAI-compatible providers) and `<provider> API error (<status>): <text>` (Mistral, OpenAI Responses, Azure)
- Google's refusals arrive as a bare JSON body `{"error":{"code":429,...}}`, read when no leading status matches
- Bedrock's service exceptions carry an error name in front, so they reject with 502

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/models.ts`](models.ts.md)
- [`packages/completion-bridge/src/pi/relief.ts`](relief.ts.md)
- [`packages/completion-bridge/src/pi/request.ts`](request.ts.md)
- [`packages/completion-bridge/src/pi/response.ts`](response.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runCompletion`](#interface-runCompletion) | function | ×1 | ×1 | Run one chat completion on the model the request names. One refused for its limit is repeated once as `desk` says, and… | `packages/completion-bridge/src/pi/completions.ts:81-129` |

<a id="interface-runCompletion"></a>

**`runCompletion`** · `packages/completion-bridge/src/pi/completions.ts:81-129` · function · ×1 files · ×1 uses

```ts
export async function runCompletion(
  models: Models,
  request: CompletionRequest,
  signal: AbortSignal,
  desk: ReliefDesk,
): Promise<CompletionResult>
```

Run one chat completion on the model the request names. One refused for its limit is repeated once as `desk` says, and
again after a refused API key: on the next key it names, or on the login when it names none.
