# `pi-host/src/gateway/models.ts`

Model listing and lookup, limited to D13's providers.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/openai.ts`](openai.ts.md)

## Imported by

- [`pi-host/src/gateway/completions.ts`](completions.ts.md)
- [`pi-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`modelsBody`](#interface-modelsBody) | function | ×1 | ×1 | The OpenAI model list with each model's Pi thinking ladder. | `pi-host/src/gateway/models.ts:30-53` |
| [`resolveModel`](#interface-resolveModel) | function | ×1 | ×1 | Look up `&lt;provider>/&lt;model>` (or a bare model id, first match) among the listed providers. | `pi-host/src/gateway/models.ts:18-27` |
| [`listedProvider`](#interface-listedProvider) | function | ×0 | ×0 | D13: Anthropic (subscription) plus providers with an API key (`models.json` custom ones like `ollama` too), never Codex. | `pi-host/src/gateway/models.ts:11-15` |

<a id="interface-modelsBody"></a>

**`modelsBody`** · `pi-host/src/gateway/models.ts:30-53` · function · ×1 files · ×1 uses

```ts
export async function modelsBody(models: Models)
```

The OpenAI model list with each model's Pi thinking ladder.

<a id="interface-resolveModel"></a>

**`resolveModel`** · `pi-host/src/gateway/models.ts:18-27` · function · ×1 files · ×1 uses

```ts
export async function resolveModel(models: Models, id: unknown): Promise<Model<Api>>
```

Look up `<provider>/<model>` (or a bare model id, first match) among the listed providers.

<a id="interface-listedProvider"></a>

**`listedProvider`** · `pi-host/src/gateway/models.ts:11-15` · function · ×0 files · ×0 uses

```ts
export async function listedProvider(models: Models, providerId: string): Promise<boolean>
```

D13: Anthropic (subscription) plus providers with an API key (`models.json` custom ones like `ollama` too), never Codex.
