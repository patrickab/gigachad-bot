# `src/frontend/features/pi/piModels.ts`

Translates a model's name between the harness's form, Pi's provider and id, and catalogue selectors.

Consumes:
- The harness's model slug and the model catalogue's selectors

Provides:
- Pi's model from a harness model, the gateway's `<provider>/<id>` of a Pi model, and the Pi model a selector names

Facts:
- The slug is split at its first slash; without one the harness is the provider
- The id of a model of provider `gateway` is already the gateway's full id
- For a selector, a model of the session's own provider wins over the `gateway` one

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
| [`piModelFor`](#interface-piModelFor) | function | ×3 | ×3 | The model a catalog selector names, preferring the session's own provider to `gateway`. | `src/frontend/features/pi/piModels.ts:22-26` |
| [`piModelOf`](#interface-piModelOf) | function | ×3 | ×3 | Splits Pi's `&lt;provider>/&lt;id>` slug at its first slash; a model without one belongs to the harness. | `src/frontend/features/pi/piModels.ts:7-11` |
| [`piGatewayId`](#interface-piGatewayId) | function | ×1 | ×2 | The gateway's `&lt;provider>/&lt;id>` of a Pi model. The `id` of a model of provider `gateway` is that already: `gateway` +… | `src/frontend/features/pi/piModels.ts:17-19` |

<a id="interface-piModelFor"></a>

**`piModelFor`** · `src/frontend/features/pi/piModels.ts:22-26` · function · ×3 files · ×3 uses

```ts
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model a catalog selector names, preferring the session's own provider to `gateway`.

<a id="interface-piModelOf"></a>

**`piModelOf`** · `src/frontend/features/pi/piModels.ts:7-11` · function · ×3 files · ×3 uses

```ts
export function piModelOf(harness: Harness, model: Model): PiModel
```

Splits Pi's `<provider>/<id>` slug at its first slash; a model without one belongs to the harness.

<a id="interface-piGatewayId"></a>

**`piGatewayId`** · `src/frontend/features/pi/piModels.ts:17-19` · function · ×1 files · ×2 uses

```ts
export function piGatewayId(model: PiModel): string
```

The gateway's `<provider>/<id>` of a Pi model.
The `id` of a model of provider `gateway` is that already: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
