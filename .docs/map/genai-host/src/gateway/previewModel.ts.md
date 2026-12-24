# `genai-host/src/gateway/previewModel.ts`

The preview model pin (contract preview-model-pin): `GIGACHAD_PREVIEW_MODEL` names the one model every model call of…

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](../engine/index.ts.md)
- [`genai-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_MODEL`](#interface-PREVIEW_MODEL) | constant | ×2 | ×2 | This genai-host's pinned model, undefined when not pinned. | `genai-host/src/gateway/previewModel.ts:34` |
| [`PREVIEW_MODEL_VARIABLE`](#interface-PREVIEW_MODEL_VARIABLE) | constant | ×0 | ×0 |  | `genai-host/src/gateway/previewModel.ts:17` |
| [`readPreviewModel`](#interface-readPreviewModel) | function | ×0 | ×0 | The pinned `&lt;provider>/&lt;model id>` from `environment`, undefined when unset or empty; throws for a model `bridge` does… | `genai-host/src/gateway/previewModel.ts:20-31` |

<a id="interface-PREVIEW_MODEL"></a>

**`PREVIEW_MODEL`** · `genai-host/src/gateway/previewModel.ts:34` · constant · ×2 files · ×2 uses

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
