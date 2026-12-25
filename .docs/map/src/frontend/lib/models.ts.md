# `src/frontend/lib/models.ts`

Helpers for the model selector: translate model ids, name models and order their providers

Models are stored under selector ids that predate the Pi gateway (the service that runs completions), which names some of them differently. This file maps between both and prepares the catalog for display.

Consumes:
- The backend's model catalog, with its provider groups and Ollama models

Provides:
- Translation between stored selector ids and the gateway's ids
- The catalog reduced to what a runtime offers, and providers in the user's saved tab order

Invariants:
- Id translation, the Pi source name and the Pi label mirror the backend's pi_models module and must change with it

Facts:
- Stored ids keep the old litellm_proxy prefix and the provider name gemini, which the gateway calls google; renaming them would orphan stored choices
- Pi models keep their provider in the shown name, so equal model names stay distinct under the single Pi tab
- Providers missing from the saved order come last, alphabetically

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/ContextUsage.tsx`](../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](../features/mobile/chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/piModels.ts`](../features/pi/piModels.ts.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`displayName`](#interface-displayName) | function | ×4 | ×9 |  | `src/frontend/lib/models.ts:45-51` |
| [`qualifiedModelIds`](#interface-qualifiedModelIds) | function | ×4 | ×5 | A provider's models as `provider_id/model` ids. | `src/frontend/lib/models.ts:25-27` |
| [`gatewayModelId`](#interface-gatewayModelId) | function | ×3 | ×3 | The gateway's `&lt;provider>/&lt;id>` of a stored selector, mirror of backend `pi_models.gateway_model_id`: `litellm_proxy/x`… | `src/frontend/lib/models.ts:16-22` |
| [`PI_MODEL_SOURCE`](#interface-PI_MODEL_SOURCE) | constant | ×2 | ×2 | `source` of the catalog row holding every Pi gateway pick (backend `pi_models.SOURCE`). | `src/frontend/lib/models.ts:9` |
| [`PI_PROVIDER_LABEL`](#interface-PI_PROVIDER_LABEL) | constant | ×2 | ×6 | Label of that row, one selector tab listing `&lt;pi-provider>/&lt;model>` (backend `pi_models.PROVIDER_LABEL`). | `src/frontend/lib/models.ts:11` |
| [`orderProviders`](#interface-orderProviders) | function | ×2 | ×2 | `providers` in the saved tab order. Unlisted providers (never dragged, or new since the order was saved) fall to the… | `src/frontend/lib/models.ts:56-65` |
| [`PI_LITELLM_ID`](#interface-PI_LITELLM_ID) | constant | ×1 | ×1 | Stored selector prefix of Pi gateway models, kept from before Pi: `litellm_proxy/&lt;pi-provider>/&lt;id>`. | `src/frontend/lib/models.ts:7` |
| [`REASONING_LEVELS`](#interface-REASONING_LEVELS) | constant | ×1 | ×1 |  | `src/frontend/lib/models.ts:4` |
| [`catalogOffering`](#interface-catalogOffering) | function | ×1 | ×1 | `models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers. | `src/frontend/lib/models.ts:36-43` |
| [`selectorIdOf`](#interface-selectorIdOf) | function | ×1 | ×1 | The catalog's selector id for the gateway's `&lt;provider>/&lt;id>`, that id itself when no catalog entry names it. | `src/frontend/lib/models.ts:30-33` |

<a id="interface-displayName"></a>

**`displayName`** · `src/frontend/lib/models.ts:45-51` · function · ×4 files · ×9 uses

```ts
export function displayName(m: string): string
```

<a id="interface-qualifiedModelIds"></a>

**`qualifiedModelIds`** · `src/frontend/lib/models.ts:25-27` · function · ×4 files · ×5 uses

```ts
export function qualifiedModelIds(provider: ModelProvider): string[]
```

A provider's models as `provider_id/model` ids.

<a id="interface-gatewayModelId"></a>

**`gatewayModelId`** · `src/frontend/lib/models.ts:16-22` · function · ×3 files · ×3 uses

```ts
export function gatewayModelId(selector: string): string
```

The gateway's `<provider>/<id>` of a stored selector, mirror of backend `pi_models.gateway_model_id`: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

<a id="interface-PI_MODEL_SOURCE"></a>

**`PI_MODEL_SOURCE`** · `src/frontend/lib/models.ts:9` · constant · ×2 files · ×2 uses

```ts
export const PI_MODEL_SOURCE
```

`source` of the catalog row holding every Pi gateway pick (backend `pi_models.SOURCE`).

<a id="interface-PI_PROVIDER_LABEL"></a>

**`PI_PROVIDER_LABEL`** · `src/frontend/lib/models.ts:11` · constant · ×2 files · ×6 uses

```ts
export const PI_PROVIDER_LABEL
```

Label of that row, one selector tab listing `<pi-provider>/<model>` (backend `pi_models.PROVIDER_LABEL`).

<a id="interface-orderProviders"></a>

**`orderProviders`** · `src/frontend/lib/models.ts:56-65` · function · ×2 files · ×2 uses

```ts
export function orderProviders<T extends { label: string }>(providers: T[], tabOrder: string[]): T[]
```

`providers` in the saved tab order. Unlisted providers (never dragged, or new
 since the order was saved) fall to the end, alphabetical, the same rank rule
 PromptStore uses for prompt display order.

<a id="interface-PI_LITELLM_ID"></a>

**`PI_LITELLM_ID`** · `src/frontend/lib/models.ts:7` · constant · ×1 files · ×1 uses

```ts
export const PI_LITELLM_ID
```

Stored selector prefix of Pi gateway models, kept from before Pi: `litellm_proxy/<pi-provider>/<id>`.

<a id="interface-REASONING_LEVELS"></a>

**`REASONING_LEVELS`** · `src/frontend/lib/models.ts:4` · constant · ×1 files · ×1 uses

```ts
export const REASONING_LEVELS
```

<a id="interface-catalogOffering"></a>

**`catalogOffering`** · `src/frontend/lib/models.ts:36-43` · function · ×1 files · ×1 uses

```ts
export function catalogOffering(models: ModelsResponse, gatewayIds: ReadonlySet<string>): ModelsResponse
```

`models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers.

<a id="interface-selectorIdOf"></a>

**`selectorIdOf`** · `src/frontend/lib/models.ts:30-33` · function · ×1 files · ×1 uses

```ts
export function selectorIdOf(models: ModelsResponse, gatewayId: string): string
```

The catalog's selector id for the gateway's `<provider>/<id>`, that id itself when no catalog entry names it.
