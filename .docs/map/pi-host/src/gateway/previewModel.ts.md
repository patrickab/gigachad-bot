# `pi-host/src/gateway/previewModel.ts`

Environment pin (GIGACHAD_PREVIEW_MODEL) that forces every model call of one pi-host onto a single model.

Overrides the model of every createSession, setModel, turn-start refresh and gateway completion in that pi-host, whatever role, caller or user setting asks. It is a process-wide layer above every other model choice; the shared Pi engine's setup is not changed.

Consumes:
- GIGACHAD_PREVIEW_MODEL environment variable
- serves() of the completion bridge the routes use (completionBridge.ts)

Provides:
- readPreviewModel, PREVIEW_MODEL

Invariants:
- Set but not served by the bridge, or without a provider: pi-host fails at start naming the value; an unreadable catalogue fails with its own error
- Unset or empty: the bridge is asked nothing, so no Pi runtime is created at start

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/models.ts`](models.ts.md)
- [`pi-host/src/gateway/openai.ts`](openai.ts.md)
- [`pi-host/src/gateway/runtime.ts`](runtime.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](../engine/index.ts.md)
- [`pi-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_MODEL`](#interface-PREVIEW_MODEL) | constant | ×2 | ×2 | This pi-host's pinned model, undefined when not pinned. | `pi-host/src/gateway/previewModel.ts:41` |
| [`PREVIEW_MODEL_VARIABLE`](#interface-PREVIEW_MODEL_VARIABLE) | constant | ×0 | ×0 |  | `pi-host/src/gateway/previewModel.ts:19` |
| [`readPreviewModel`](#interface-readPreviewModel) | function | ×0 | ×0 | The pinned `&lt;provider>/&lt;model id>` from `environment`, undefined when unset or empty; throws for a model Pi lacks. | `pi-host/src/gateway/previewModel.ts:22-38` |

<a id="interface-PREVIEW_MODEL"></a>

**`PREVIEW_MODEL`** · `pi-host/src/gateway/previewModel.ts:41` · constant · ×2 files · ×2 uses

```ts
export const PREVIEW_MODEL: string | undefined
```

This pi-host's pinned model, undefined when not pinned.

<a id="interface-PREVIEW_MODEL_VARIABLE"></a>

**`PREVIEW_MODEL_VARIABLE`** · `pi-host/src/gateway/previewModel.ts:19` · constant · ×0 files · ×0 uses

```ts
export const PREVIEW_MODEL_VARIABLE
```

<a id="interface-readPreviewModel"></a>

**`readPreviewModel`** · `pi-host/src/gateway/previewModel.ts:22-38` · function · ×0 files · ×0 uses

```ts
export async function readPreviewModel(
  environment: Record<string, string | undefined>,
  models: () => Promise<Models>,
): Promise<string | undefined>
```

The pinned `<provider>/<model id>` from `environment`, undefined when unset or empty; throws for a model Pi lacks.
