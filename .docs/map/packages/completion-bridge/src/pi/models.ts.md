# `packages/completion-bridge/src/pi/models.ts`

Model listing and lookup of the Pi adapter, limited to the providers the bridge may serve.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)
- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findServedModel`](#interface-findServedModel) | function | ×1 | ×1 | Look up `&lt;provider>/&lt;model>` (or a bare model id, first match) among the listed providers. | `packages/completion-bridge/src/pi/models.ts:34-42` |
| [`listedModels`](#interface-listedModels) | function | ×1 | ×1 | The models with a usable login, each with its Pi thinking ladder. | `packages/completion-bridge/src/pi/models.ts:53-73` |
| [`resolveModel`](#interface-resolveModel) | function | ×1 | ×1 | The model a request names; `id` comes from an unvalidated body. | `packages/completion-bridge/src/pi/models.ts:45-50` |

<a id="interface-findServedModel"></a>

**`findServedModel`** · `packages/completion-bridge/src/pi/models.ts:34-42` · function · ×1 files · ×1 uses

```ts
export async function findServedModel(models: Models, id: string): Promise<Model<Api> | undefined>
```

Look up `<provider>/<model>` (or a bare model id, first match) among the listed providers.

<a id="interface-listedModels"></a>

**`listedModels`** · `packages/completion-bridge/src/pi/models.ts:53-73` · function · ×1 files · ×1 uses

```ts
export async function listedModels(models: Models): Promise<CompletionModel[]>
```

The models with a usable login, each with its Pi thinking ladder.

<a id="interface-resolveModel"></a>

**`resolveModel`** · `packages/completion-bridge/src/pi/models.ts:45-50` · function · ×1 files · ×1 uses

```ts
export async function resolveModel(models: Models, id: unknown): Promise<Model<Api>>
```

The model a request names; `id` comes from an unvalidated body.
