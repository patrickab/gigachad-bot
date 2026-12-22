# `pi-host/src/gateway/models.ts`

Model listing and lookup for the completion gateway, limited to the allowed providers and the user's Vibe plan.

Which models threads can use: Anthropic plus API-key providers (including models.json custom ones), never Codex; Mistral limited by ~/.pi/agent/vibe-plan-models.json when present.

Consumes:
- pi-ai Models
- ~/.pi/agent/vibe-plan-models.json

Provides:
- listedProvider, resolveModel, modelsBody, vibePlanModels

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/openai.ts`](openai.ts.md)

## Imported by

- [`pi-host/src/gateway/completions.ts`](completions.ts.md)
- [`pi-host/src/gateway/index.ts`](index.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](previewModel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveModel`](#interface-resolveModel) | function | ×2 | ×2 | Look up `&lt;provider>/&lt;model>` (or a bare model id, first match) among the listed providers. | `pi-host/src/gateway/models.ts:36-45` |
| [`modelsBody`](#interface-modelsBody) | function | ×1 | ×1 | The OpenAI model list with each model's Pi thinking ladder. | `pi-host/src/gateway/models.ts:48-71` |
| [`listedProvider`](#interface-listedProvider) | function | ×0 | ×0 | D13: Anthropic (subscription) plus providers with an API key (`models.json` custom ones like `ollama` too), never Codex. | `pi-host/src/gateway/models.ts:29-33` |
| [`vibePlanModels`](#interface-vibePlanModels) | function | ×0 | ×0 | Mistral ids on the user's Vibe plan, written by `~/.os/scripts/sync-vibe-models.mjs`. Absent file means no restriction;… | `pi-host/src/gateway/models.ts:16-22` |

<a id="interface-resolveModel"></a>

**`resolveModel`** · `pi-host/src/gateway/models.ts:36-45` · function · ×2 files · ×2 uses

```ts
export async function resolveModel(models: Models, id: unknown): Promise<Model<Api>>
```

Look up `<provider>/<model>` (or a bare model id, first match) among the listed providers.

<a id="interface-modelsBody"></a>

**`modelsBody`** · `pi-host/src/gateway/models.ts:48-71` · function · ×1 files · ×1 uses

```ts
export async function modelsBody(models: Models)
```

The OpenAI model list with each model's Pi thinking ladder.

<a id="interface-listedProvider"></a>

**`listedProvider`** · `pi-host/src/gateway/models.ts:29-33` · function · ×0 files · ×0 uses

```ts
export async function listedProvider(models: Models, providerId: string): Promise<boolean>
```

D13: Anthropic (subscription) plus providers with an API key (`models.json` custom ones like `ollama` too), never Codex.

<a id="interface-vibePlanModels"></a>

**`vibePlanModels`** · `pi-host/src/gateway/models.ts:16-22` · function · ×0 files · ×0 uses

```ts
export function vibePlanModels(path = `${homedir()}/.pi/agent/vibe-plan-models.json`): Set<string> | undefined
```

Mistral ids on the user's Vibe plan, written by `~/.os/scripts/sync-vibe-models.mjs`.
Absent file means no restriction; Pi cannot hide built-in models, so the gateway filters.
