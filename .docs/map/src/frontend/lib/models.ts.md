# `src/frontend/lib/models.ts`

Helpers for model selectors: translate model ids, name models and group the catalog for every model picker.

Models are stored under selector ids that predate the Pi gateway (the service that runs completions), which names some of them differently. This file maps between both and turns the catalog into the groups that pickers list.

Consumes:
- The backend's model catalog: provider groups, Ollama models, unavailable models and the saved tab order

Provides:
- Translation between stored selector ids and the gateway's ids
- The catalog reduced to what a runtime offers
- The picker groups: served models only, Pi's split by Pi provider, sorted by display name, in the saved tab order, without empty groups

Invariants:
- Id translation and the Pi source name mirror the backend's pi_models module and must change with it
- Group labels are what the saved tab order stores, so renaming a label loses its saved place

Facts:
- Stored ids keep the old litellm_proxy prefix and the provider name gemini, which the gateway calls google; renaming them would orphan stored choices
- A Pi model's display name keeps its provider segment, which also decides its group
- Groups missing from the saved order come last, alphabetically
- The gateway id of a stored selector and the Pi source are held equal to the backend's by the shared cases in `lib/__tests__/piModelCases.json`

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/ContextUsage.tsx`](../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useSeedModel.ts`](../features/chat/useSeedModel.ts.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](../features/mobile/chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/piModels.ts`](../features/pi/piModels.ts.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../hooks/usePreviewModels.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`gatewayModelId`](#interface-gatewayModelId) | function | ×5 | ×5 | The gateway's `&lt;provider>/&lt;id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`. | `src/frontend/lib/models.ts:14-20` |
| [`selectorIdOf`](#interface-selectorIdOf) | function | ×4 | ×4 | The catalog's selector id for the gateway's `&lt;provider>/&lt;id>`, that id itself when no catalog entry names it. | `src/frontend/lib/models.ts:28-31` |
| [`servedModel`](#interface-servedModel) | function | ×4 | ×5 | `model` if the catalog serves it, else null; unchanged while the catalog is still loading. | `src/frontend/lib/models.ts:95-99` |
| [`displayName`](#interface-displayName) | function | ×3 | ×5 | A selector without its provider prefix; a Pi model keeps its Pi provider (`anthropic/claude-opus-5`). | `src/frontend/lib/models.ts:44-48` |
| [`modelGroups`](#interface-modelGroups) | function | ×3 | ×4 | The served models, one group per provider (Pi's split by Pi provider) in the saved tab order, sorted by display name,… | `src/frontend/lib/models.ts:71-80` |
| [`PI_LITELLM_ID`](#interface-PI_LITELLM_ID) | constant | ×1 | ×1 | Prefix of a Pi model in stored selectors: `litellm_proxy/&lt;pi-provider>/&lt;id>`. | `src/frontend/lib/models.ts:7` |
| [`PI_MODEL_SOURCE`](#interface-PI_MODEL_SOURCE) | constant | ×1 | ×2 | `source` of the catalog row that holds the models picked from Pi. | `src/frontend/lib/models.ts:9` |
| [`catalogOffering`](#interface-catalogOffering) | function | ×1 | ×1 | `models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers. | `src/frontend/lib/models.ts:34-41` |
| [`ModelGroup`](#interface-ModelGroup) | interface | ×0 | ×0 | One tab of a model picker, its models as selector ids. | `src/frontend/lib/models.ts:51-54` |
| [`REASONING_LEVELS`](#interface-REASONING_LEVELS) | constant | ×0 | ×0 |  | `src/frontend/lib/models.ts:4` |
| [`qualifiedModelIds`](#interface-qualifiedModelIds) | function | ×0 | ×0 | A provider's models as `provider_id/model` ids. | `src/frontend/lib/models.ts:23-25` |

<a id="interface-gatewayModelId"></a>

**`gatewayModelId`** · `src/frontend/lib/models.ts:14-20` · function · ×5 files · ×5 uses

```ts
export function gatewayModelId(selector: string): string
```

The gateway's `<provider>/<id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

<a id="interface-selectorIdOf"></a>

**`selectorIdOf`** · `src/frontend/lib/models.ts:28-31` · function · ×4 files · ×4 uses

```ts
export function selectorIdOf(models: ModelsResponse, gatewayId: string): string
```

The catalog's selector id for the gateway's `<provider>/<id>`, that id itself when no catalog entry names it.

<a id="interface-servedModel"></a>

**`servedModel`** · `src/frontend/lib/models.ts:95-99` · function · ×4 files · ×5 uses

```ts
export function servedModel(catalog: ModelsResponse | null | undefined, model: string | null): string | null
```

`model` if the catalog serves it, else null; unchanged while the catalog is still loading.

<a id="interface-displayName"></a>

**`displayName`** · `src/frontend/lib/models.ts:44-48` · function · ×3 files · ×5 uses

```ts
export function displayName(m: string): string
```

A selector without its provider prefix; a Pi model keeps its Pi provider (`anthropic/claude-opus-5`).

<a id="interface-modelGroups"></a>

**`modelGroups`** · `src/frontend/lib/models.ts:71-80` · function · ×3 files · ×4 uses

```ts
export function modelGroups(catalog: ModelsResponse): ModelGroup[]
```

The served models, one group per provider (Pi's split by Pi provider) in the saved tab order, sorted by display name, without empty groups.

<a id="interface-PI_LITELLM_ID"></a>

**`PI_LITELLM_ID`** · `src/frontend/lib/models.ts:7` · constant · ×1 files · ×1 uses

```ts
export const PI_LITELLM_ID
```

Prefix of a Pi model in stored selectors: `litellm_proxy/<pi-provider>/<id>`.

<a id="interface-PI_MODEL_SOURCE"></a>

**`PI_MODEL_SOURCE`** · `src/frontend/lib/models.ts:9` · constant · ×1 files · ×2 uses

```ts
export const PI_MODEL_SOURCE
```

`source` of the catalog row that holds the models picked from Pi.

<a id="interface-catalogOffering"></a>

**`catalogOffering`** · `src/frontend/lib/models.ts:34-41` · function · ×1 files · ×1 uses

```ts
export function catalogOffering(models: ModelsResponse, gatewayIds: ReadonlySet<string>): ModelsResponse
```

`models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers.

<a id="interface-ModelGroup"></a>

**`ModelGroup`** · `src/frontend/lib/models.ts:51-54` · interface · ×0 files · ×0 uses

```ts
export interface ModelGroup
```

One tab of a model picker, its models as selector ids.

<a id="interface-REASONING_LEVELS"></a>

**`REASONING_LEVELS`** · `src/frontend/lib/models.ts:4` · constant · ×0 files · ×0 uses

```ts
export const REASONING_LEVELS
```

<a id="interface-qualifiedModelIds"></a>

**`qualifiedModelIds`** · `src/frontend/lib/models.ts:23-25` · function · ×0 files · ×0 uses

```ts
export function qualifiedModelIds(provider: ModelProvider): string[]
```

A provider's models as `provider_id/model` ids.
