# `genai-host/src/gateway/previewModel.ts`

Pins a genai-host's chat completions and agent threads to one model from the environment, so review previews stay cheap.

A review preview runs its own genai-host on the shared Pi setup. The pin puts its model calls on one cheap model without changing that setup, apart from models a person picks in a model menu there.

Consumes:
- GIGACHAD_PREVIEW_MODEL in the form <provider>/<model id>, read once at start
- The completion bridge, asked whether it serves that model

Provides:
- The pinned model for the HTTP gateway, the engine bridge and the cheap questions, undefined when nothing is pinned

Invariants:
- An unset or empty pin asks the bridge nothing, so no Pi runtime is created
- A set value the bridge does not serve makes loading the module fail, so genai-host does not start instead of falling back

State:
- Picked models, in picked-models.json under GIGACHAD_TOOLS_STATE_DIR, in memory without it

Facts:
- The check is a top-level await: every module importing this one waits for it

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/agents.ts`](../engine/agents.ts.md)
- [`genai-host/src/engine/index.ts`](../engine/index.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](../engine/threadSetup.ts.md)
- [`genai-host/src/gateway/cheapModel.ts`](cheapModel.ts.md)
- [`genai-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewPin`](#interface-PreviewPin) | type | ×3 | ×5 |  | `genai-host/src/gateway/previewModel.ts:40-46` |
| [`PREVIEW_MODEL`](#interface-PREVIEW_MODEL) | constant | ×2 | ×2 | This genai-host's pinned model, undefined when not pinned. | `genai-host/src/gateway/previewModel.ts:70` |
| [`PREVIEW_PIN`](#interface-PREVIEW_PIN) | constant | ×2 | ×2 | This genai-host's pin, undefined when not pinned. | `genai-host/src/gateway/previewModel.ts:75-76` |
| [`PREVIEW_MODEL_VARIABLE`](#interface-PREVIEW_MODEL_VARIABLE) | constant | ×0 | ×0 |  | `genai-host/src/gateway/previewModel.ts:21` |
| [`PreviewModels`](#interface-PreviewModels) | type | ×0 | ×0 | What a preview's model calls run on: `model`, and the `picked` ones where they are asked for. | `genai-host/src/gateway/previewModel.ts:38` |
| [`createPreviewPin`](#interface-createPreviewPin) | function | ×0 | ×0 | A pin to `model` whose picks are kept in the JSON file `path`, in memory without one. | `genai-host/src/gateway/previewModel.ts:49-67` |
| [`readPreviewModel`](#interface-readPreviewModel) | function | ×0 | ×0 | The pinned `&lt;provider>/&lt;model id>` from `environment`, undefined when unset or empty; throws for a model `bridge` does… | `genai-host/src/gateway/previewModel.ts:24-35` |

<a id="interface-PreviewPin"></a>

**`PreviewPin`** · `genai-host/src/gateway/previewModel.ts:40-46` · type · ×3 files · ×5 uses

```ts
export type PreviewPin
```

<a id="interface-PREVIEW_MODEL"></a>

**`PREVIEW_MODEL`** · `genai-host/src/gateway/previewModel.ts:70` · constant · ×2 files · ×2 uses

```ts
export const PREVIEW_MODEL: string | undefined
```

This genai-host's pinned model, undefined when not pinned.

<a id="interface-PREVIEW_PIN"></a>

**`PREVIEW_PIN`** · `genai-host/src/gateway/previewModel.ts:75-76` · constant · ×2 files · ×2 uses

```ts
export const PREVIEW_PIN: PreviewPin | undefined
```

This genai-host's pin, undefined when not pinned.

<a id="interface-PREVIEW_MODEL_VARIABLE"></a>

**`PREVIEW_MODEL_VARIABLE`** · `genai-host/src/gateway/previewModel.ts:21` · constant · ×0 files · ×0 uses

```ts
export const PREVIEW_MODEL_VARIABLE
```

<a id="interface-PreviewModels"></a>

**`PreviewModels`** · `genai-host/src/gateway/previewModel.ts:38` · type · ×0 files · ×0 uses

```ts
export type PreviewModels
```

What a preview's model calls run on: `model`, and the `picked` ones where they are asked for.

<a id="interface-createPreviewPin"></a>

**`createPreviewPin`** · `genai-host/src/gateway/previewModel.ts:49-67` · function · ×0 files · ×0 uses

```ts
export function createPreviewPin(model: string, path?: string): PreviewPin
```

A pin to `model` whose picks are kept in the JSON file `path`, in memory without one.

<a id="interface-readPreviewModel"></a>

**`readPreviewModel`** · `genai-host/src/gateway/previewModel.ts:24-35` · function · ×0 files · ×0 uses

```ts
export async function readPreviewModel(
  environment: Record<string, string | undefined>,
  bridge: Pick<CompletionBridge, "serves">,
): Promise<string | undefined>
```

The pinned `<provider>/<model id>` from `environment`, undefined when unset or empty; throws for a model `bridge` does not serve.
