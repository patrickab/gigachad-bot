# `genai-host/src/answer-schemas.ts`

The shapes of the answers genai-host gives the backend. `PYTHON_MODELS` names those the backend's Python models are…

## Directory

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/explorations.ts`](explorations.ts.md)
- [`genai-host/src/gateway/cheapModel.ts`](gateway/cheapModel.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](gateway/previewModel.ts.md)
- [`genai-host/src/library.ts`](library.ts.md)
- [`genai-host/src/logins.ts`](logins.ts.md)
- [`genai-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`genai-host/src/server.ts`](server.ts.md)
- [`genai-host/src/tools/process.ts`](tools/process.ts.md)
- [`genai-host/src/zettelkasten/routes.ts`](zettelkasten/routes.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](zettelkasten/store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Answer`](#interface-Answer) | type | ×10 | ×22 | The type of the answer `PYTHON_MODELS` lists under `Name`. | `genai-host/src/answer-schemas.ts:256` |
| [`PYTHON_MODELS`](#interface-PYTHON_MODELS) | constant | ×0 | ×0 | What Python code reads, by class name. | `genai-host/src/answer-schemas.ts:206-253` |

<a id="interface-Answer"></a>

**`Answer`** · `genai-host/src/answer-schemas.ts:256` · type · ×10 files · ×22 uses

```ts
export type Answer<Name extends keyof typeof PYTHON_MODELS>
```

The type of the answer `PYTHON_MODELS` lists under `Name`.

<a id="interface-PYTHON_MODELS"></a>

**`PYTHON_MODELS`** · `genai-host/src/answer-schemas.ts:206-253` · constant · ×0 files · ×0 uses

```ts
export const PYTHON_MODELS
```

What Python code reads, by class name.
