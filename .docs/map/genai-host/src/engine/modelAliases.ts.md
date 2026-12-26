# `genai-host/src/engine/modelAliases.ts`

The model an agent written elsewhere names: a family (`sonnet`) or a full name (`claude-sonnet-4-5`), looked up in the…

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
