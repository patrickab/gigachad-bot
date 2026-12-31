# `genai-host/src/engine/modelAliases.ts`

Turns the model name an agent file uses, such as `sonnet`, into a model the engine lists.

Consumes:
- The models the engine's harnesses list

Provides:
- The newest model of a family, or the model of exactly that name, preferring Anthropic's own provider

Invariants:
- A lookup never rejects and ends after 3 seconds, also while the engine is unreachable

Facts:
- Family matching knows only Claude names, with or without release date

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imported by

- [`genai-host/src/engine/agents.ts`](agents.ts.md)
- [`genai-host/src/tools/subagents.ts`](../tools/subagents.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createModelOf`](#interface-createModelOf) | function | ×1 | ×1 | A lookup that fails or takes too long answers undefined. | `genai-host/src/engine/modelAliases.ts:22-36` |
| [`modelOfAlias`](#interface-modelOfAlias) | function | ×1 | ×2 | The model of `modelIds` that `alias` names: of a family its newest, else the one of exactly that name. | `genai-host/src/engine/modelAliases.ts:39-46` |

<a id="interface-createModelOf"></a>

**`createModelOf`** · `genai-host/src/engine/modelAliases.ts:22-36` · function · ×1 files · ×1 uses

```ts
export function createModelOf(engine: () => Promise<Engine>): (alias: string) => Promise<ModelId | undefined>
```

A lookup that fails or takes too long answers undefined.

<a id="interface-modelOfAlias"></a>

**`modelOfAlias`** · `genai-host/src/engine/modelAliases.ts:39-46` · function · ×1 files · ×2 uses

```ts
export function modelOfAlias(modelIds: readonly ModelId[], alias: string): ModelId | undefined
```

The model of `modelIds` that `alias` names: of a family its newest, else the one of exactly that name.
