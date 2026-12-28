# `genai-host/src/gateway/cheapModel.ts`

Asks a cheap language model one question, for small chores such as choosing a folder for a note.

Consumes:
- `settings.models.cheap` of this checkout's factory.yaml, else `models.cheap` of packages/agent-factory/defaults.yaml
- The completion bridge

Provides:
- One plain-text answer to one request, without system prompt, tools or conversation, given up after 30 seconds; no text is an error
- `POST /cheap/answers {request}` -> `{text}`, the backend's route to the same question

Invariants:
- A pinned preview model wins over the `cheap` tier of both settings files, which are read on every call

Facts:
- `POST /cheap/answers` is protected only by the full-token check in server.ts
- It reads the factory's settings files itself, not through factory code
- The request carries no output schema, reasoning effort or token limit: callers parse the text themselves

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`askCheapModel`](#interface-askCheapModel) | function | ×1 | ×1 |  | `genai-host/src/gateway/cheapModel.ts:18-24` |
| [`handleCheapAnswer`](#interface-handleCheapAnswer) | function | ×1 | ×1 | `POST /cheap/answers {request}` -> `{text}`; `undefined` for any other path. | `genai-host/src/gateway/cheapModel.ts:27-33` |
| [`cheapModel`](#interface-cheapModel) | function | ×0 | ×0 |  | `genai-host/src/gateway/cheapModel.ts:10-16` |

<a id="interface-askCheapModel"></a>

**`askCheapModel`** · `genai-host/src/gateway/cheapModel.ts:18-24` · function · ×1 files · ×1 uses

```ts
export async function askCheapModel(request: string): Promise<string>
```

<a id="interface-handleCheapAnswer"></a>

**`handleCheapAnswer`** · `genai-host/src/gateway/cheapModel.ts:27-33` · function · ×1 files · ×1 uses

```ts
export async function handleCheapAnswer(request: Request, url: URL): Promise<Response | undefined>
```

`POST /cheap/answers {request}` -> `{text}`; `undefined` for any other path.

<a id="interface-cheapModel"></a>

**`cheapModel`** · `genai-host/src/gateway/cheapModel.ts:10-16` · function · ×0 files · ×0 uses

```ts
export async function cheapModel(root = REPOSITORY): Promise<string>
```
