# `src/frontend/features/pi/piModels.ts`

How a harness model, Pi's own model naming and the catalog's selectors name the same model. No UI: the phone uses it…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)

## Imported by

- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piModelFor`](#interface-piModelFor) | function | ×3 | ×3 | The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session… | `src/frontend/features/pi/piModels.ts:22-26` |
| [`piModelOf`](#interface-piModelOf) | function | ×3 | ×3 | A harness model as the Pi model controls name it: Pi's slug `&lt;provider>/&lt;id>` split at its first slash. | `src/frontend/features/pi/piModels.ts:7-11` |
| [`piGatewayId`](#interface-piGatewayId) | function | ×1 | ×2 | The gateway's `&lt;provider>/&lt;id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's… | `src/frontend/features/pi/piModels.ts:17-19` |

<a id="interface-piModelFor"></a>

**`piModelFor`** · `src/frontend/features/pi/piModels.ts:22-26` · function · ×3 files · ×3 uses

```ts
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session offers none.

<a id="interface-piModelOf"></a>

**`piModelOf`** · `src/frontend/features/pi/piModels.ts:7-11` · function · ×3 files · ×3 uses

```ts
export function piModelOf(harness: Harness, model: Model): PiModel
```

A harness model as the Pi model controls name it: Pi's slug `<provider>/<id>` split at its first slash.

<a id="interface-piGatewayId"></a>

**`piGatewayId`** · `src/frontend/features/pi/piModels.ts:17-19` · function · ×1 files · ×2 uses

```ts
export function piGatewayId(model: PiModel): string
```

The gateway's `<provider>/<id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's provider `gateway`
(genai-host's gateway, for providers the session has no key for) is already named so: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
