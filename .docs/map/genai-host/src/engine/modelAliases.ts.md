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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createModelOf`](#interface-createModelOf) | function | ×1 | ×1 |  | `genai-host/src/engine/modelAliases.ts:29-43` |
| [`modelOfAlias`](#interface-modelOfAlias) | function | ×0 | ×0 | The model of `modelIds` that `alias` names: of a family its newest, else the one of exactly that name. | `genai-host/src/engine/modelAliases.ts:46-53` |

<a id="interface-createModelOf"></a>

**`createModelOf`** · `genai-host/src/engine/modelAliases.ts:29-43` · function · ×1 files · ×1 uses

```ts
export function createModelOf(engine: () => Promise<Engine>): (alias: string) => Promise<ModelId | undefined>
```

<a id="interface-modelOfAlias"></a>

**`modelOfAlias`** · `genai-host/src/engine/modelAliases.ts:46-53` · function · ×0 files · ×0 uses

```ts
export function modelOfAlias(modelIds: readonly ModelId[], alias: string): ModelId | undefined
```

The model of `modelIds` that `alias` names: of a family its newest, else the one of exactly that name.
