# `genai-host/src/answer-schemas.ts`

The shapes of the answers genai-host gives the backend, from which the backend's Python models are generated.

It states each answer once for both sides of the HTTP boundary: genai-host types its answers from these schemas, and the backend reads them through generated models. It covers user memory, running terminals and previews, logins, the store, cheap model calls, notes (zettelkasten) and findings.

Consumes:
- The schema builders of harness-bridge/schema

Provides:
- The answer types genai-host's routes and tools are checked against, by name
- The list of named shapes the Python models are generated from

Invariants:
- A shape Python code reads is listed in PYTHON_MODELS under its Python class name
- A change here needs scripts/sync-factory-answers.sh, else the openapi gate fails on the lagging generated_models.py (AGENTS.md)

Facts:
- A finding's id is unique only within its exploration
- A findings section with `findings` null is a collapsed one nobody asked for; `refs` still lists every finding
- A cheap model answer's text is not checked against the contract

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
- [`genai-host/src/tools/subagents.ts`](tools/subagents.ts.md)
- [`genai-host/src/zettelkasten/routes.ts`](zettelkasten/routes.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](zettelkasten/store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Answer`](#interface-Answer) | type | ×11 | ×24 | The type of the answer `PYTHON_MODELS` lists under `Name`. | `genai-host/src/answer-schemas.ts:267` |
| [`PYTHON_MODELS`](#interface-PYTHON_MODELS) | constant | ×0 | ×0 | What Python code reads, by class name. | `genai-host/src/answer-schemas.ts:215-264` |

<a id="interface-Answer"></a>

**`Answer`** · `genai-host/src/answer-schemas.ts:267` · type · ×11 files · ×24 uses

```ts
export type Answer<Name extends keyof typeof PYTHON_MODELS>
```

The type of the answer `PYTHON_MODELS` lists under `Name`.

<a id="interface-PYTHON_MODELS"></a>

**`PYTHON_MODELS`** · `genai-host/src/answer-schemas.ts:215-264` · constant · ×0 files · ×0 uses

```ts
export const PYTHON_MODELS
```

What Python code reads, by class name.
