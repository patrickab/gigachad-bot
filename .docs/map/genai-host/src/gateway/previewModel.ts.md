# `genai-host/src/gateway/previewModel.ts`

Pins a genai-host's chat completions and agent threads to one model from the environment, so review previews stay cheap.

A review preview runs its own genai-host on the shared Pi setup. The pin forces its chat completions and its agent engine onto one model without changing that setup.

Consumes:
- GIGACHAD_PREVIEW_MODEL in the form <provider>/<model id>, read once at start
- The completion bridge, asked whether it serves that model

Provides:
- The pinned model for the HTTP gateway and the engine bridge, undefined when nothing is pinned

Invariants:
- Unset or empty: the bridge is not asked, so no Pi runtime is created
- A set value the bridge does not serve makes loading the module fail, so genai-host does not start instead of falling back

Facts:
- The check is a top-level await: every module importing this one waits for it, and a catalogue that cannot be read also stops the start
- A changed variable takes effect only after a restart

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)

## Imported by

- [`genai-host/src/engine/agents.ts`](../engine/agents.ts.md)
- [`genai-host/src/engine/index.ts`](../engine/index.ts.md)
- [`genai-host/src/gateway/cheapModel.ts`](cheapModel.ts.md)
- [`genai-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_MODEL`](#interface-PREVIEW_MODEL) | constant | ×4 | ×4 | This genai-host's pinned model, undefined when not pinned. | `genai-host/src/gateway/previewModel.ts:34` |
| [`PREVIEW_MODEL_VARIABLE`](#interface-PREVIEW_MODEL_VARIABLE) | constant | ×0 | ×0 |  | `genai-host/src/gateway/previewModel.ts:17` |
| [`readPreviewModel`](#interface-readPreviewModel) | function | ×0 | ×0 | The pinned `&lt;provider>/&lt;model id>` from `environment`, undefined when unset or empty; throws for a model `bridge` does… | `genai-host/src/gateway/previewModel.ts:20-31` |

<a id="interface-PREVIEW_MODEL"></a>

**`PREVIEW_MODEL`** · `genai-host/src/gateway/previewModel.ts:34` · constant · ×4 files · ×4 uses

```ts
export const PREVIEW_MODEL: string | undefined
```

This genai-host's pinned model, undefined when not pinned.

<a id="interface-PREVIEW_MODEL_VARIABLE"></a>

**`PREVIEW_MODEL_VARIABLE`** · `genai-host/src/gateway/previewModel.ts:17` · constant · ×0 files · ×0 uses

```ts
export const PREVIEW_MODEL_VARIABLE
```

<a id="interface-readPreviewModel"></a>

**`readPreviewModel`** · `genai-host/src/gateway/previewModel.ts:20-31` · function · ×0 files · ×0 uses

```ts
export async function readPreviewModel(
  environment: Record<string, string | undefined>,
  bridge: Pick<CompletionBridge, "serves">,
): Promise<string | undefined>
```

The pinned `<provider>/<model id>` from `environment`, undefined when unset or empty; throws for a model `bridge` does not serve.
