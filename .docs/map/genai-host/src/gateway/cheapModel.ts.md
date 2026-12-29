# `genai-host/src/gateway/cheapModel.ts`

Asks a cheap language model one question, for small chores that need no agent.

Consumes:
- `settings.models.cheap` of this checkout's factory.yaml, else `models.cheap` of packages/agent-factory/defaults.yaml
- The completion bridge
- The agents' hand-over contracts of `agent-definitions/contracts`, of which the route serves `finding_translation` alone

Provides:
- A plain-text answer to one request for genai-host's own callers, without system prompt, tools or conversation; no text is an error
- `POST /cheap/answers {request, contract}` -> `{text, model, usd}`: `text` holds the arguments of the model's call of the contract's tool as JSON text, unchecked; `usd` is null when unknown
- The route answers 400 for a missing request or an unserved contract and 502 when the model did not call the contract's tool
- Both ways give a question up after 30 seconds

Invariants:
- A pinned preview model wins over the `cheap` tier of both settings files, which are read on every call
- A caller of the route checks `text` against the contract itself

Facts:
- `POST /cheap/answers` is protected only by the full-token check in server.ts
- It reads the factory's settings files itself, not through factory code
- The route offers the model the contract's tool alone but sends no `tool_choice`, so the model can answer without calling it
- The request carries no reasoning effort or token limit

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`askCheapModel`](#interface-askCheapModel) | function | ×1 | ×1 |  | `genai-host/src/gateway/cheapModel.ts:24-29` |
| [`handleCheapAnswer`](#interface-handleCheapAnswer) | function | ×1 | ×1 | `POST /cheap/answers {request, contract}` -> `CheapAnswer`; `undefined` for any other path. | `genai-host/src/gateway/cheapModel.ts:32-54` |
| [`cheapModel`](#interface-cheapModel) | function | ×0 | ×0 |  | `genai-host/src/gateway/cheapModel.ts:16-22` |

<a id="interface-askCheapModel"></a>

**`askCheapModel`** · `genai-host/src/gateway/cheapModel.ts:24-29` · function · ×1 files · ×1 uses

```ts
export async function askCheapModel(request: string): Promise<string>
```

<a id="interface-handleCheapAnswer"></a>

**`handleCheapAnswer`** · `genai-host/src/gateway/cheapModel.ts:32-54` · function · ×1 files · ×1 uses

```ts
export async function handleCheapAnswer(
  request: Request,
  url: URL,
  bridge: Pick<Completer, "complete"> = completionBridge,
): Promise<Response | undefined>
```

`POST /cheap/answers {request, contract}` -> `CheapAnswer`; `undefined` for any other path.

<a id="interface-cheapModel"></a>

**`cheapModel`** · `genai-host/src/gateway/cheapModel.ts:16-22` · function · ×0 files · ×0 uses

```ts
export async function cheapModel(root = REPOSITORY): Promise<string>
```
