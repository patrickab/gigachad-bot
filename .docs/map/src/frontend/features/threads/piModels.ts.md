# `src/frontend/features/threads/piModels.ts`

Translates between the names of one model: the harness's, Pi's `provider` and `id`, and the catalog's selectors.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/threads/threadStart.tsx`](threadStart.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piModelFor`](#interface-piModelFor) | function | ×2 | ×2 | The model a catalog selector names, preferring the session's own provider to `gateway`. | `src/frontend/features/threads/piModels.ts:23-27` |
| [`piModelOf`](#interface-piModelOf) | function | ×2 | ×2 | Splits Pi's `&lt;provider>/&lt;id>` slug at its first slash; a model without one belongs to the harness. | `src/frontend/features/threads/piModels.ts:8-12` |
| [`PiModel`](#interface-PiModel) | interface | ×1 | ×3 |  | `src/frontend/features/threads/piModels.ts:5` |
| [`piGatewayId`](#interface-piGatewayId) | function | ×1 | ×2 | The gateway's `&lt;provider>/&lt;id>` of a Pi model. The `id` of a model of provider `gateway` is that already: `gateway` +… | `src/frontend/features/threads/piModels.ts:18-20` |

<a id="interface-piModelFor"></a>

**`piModelFor`** · `src/frontend/features/threads/piModels.ts:23-27` · function · ×2 files · ×2 uses

```ts
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model a catalog selector names, preferring the session's own provider to `gateway`.

<a id="interface-piModelOf"></a>

**`piModelOf`** · `src/frontend/features/threads/piModels.ts:8-12` · function · ×2 files · ×2 uses

```ts
export function piModelOf(harness: Harness, model: Model): PiModel
```

Splits Pi's `<provider>/<id>` slug at its first slash; a model without one belongs to the harness.

<a id="interface-PiModel"></a>

**`PiModel`** · `src/frontend/features/threads/piModels.ts:5` · interface · ×1 files · ×3 uses

```ts
export interface PiModel
```

<a id="interface-piGatewayId"></a>

**`piGatewayId`** · `src/frontend/features/threads/piModels.ts:18-20` · function · ×1 files · ×2 uses

```ts
export function piGatewayId(model: PiModel): string
```

The gateway's `<provider>/<id>` of a Pi model.
The `id` of a model of provider `gateway` is that already: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
