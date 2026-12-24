# `src/frontend/lib/client/state/factoryReads.ts`

The factory lists views share (contract factory-read-client): one value, one read and one failure per action and…

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](../streams/factoryChanges.ts.md)
- [`src/frontend/lib/client/streams/pacedRuns.ts`](../streams/pacedRuns.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../domain/factoryAnswers.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryRead`](#interface-factoryRead) | function | ×4 | ×4 | The shared read of `action` with `params`: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:140-147` |
| [`subscribeFactoryReads`](#interface-subscribeFactoryReads) | function | ×2 | ×3 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:160-163` |
| [`FactoryReadAction`](#interface-FactoryReadAction) | type | ×1 | ×1 |  | `src/frontend/lib/client/state/factoryReads.ts:24` |
| [`FactoryReadAnswers`](#interface-FactoryReadAnswers) | interface | ×1 | ×1 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:17-22` |
| [`heldFactoryAnswers`](#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params. | `src/frontend/lib/client/state/factoryReads.ts:155-157` |
| [`FactoryRead`](#interface-FactoryRead) | interface | ×0 | ×0 | One shared read: its value, its failure and who shows it. | `src/frontend/lib/client/state/factoryReads.ts:27-40` |
| [`factoryResource`](#interface-factoryResource) | function | ×0 | ×0 | The shared value of one read: equal action and params give the same resource. | `src/frontend/lib/client/state/factoryReads.ts:150-152` |

<a id="interface-factoryRead"></a>

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:140-147` · function · ×4 files · ×4 uses

```ts
export function factoryRead<A extends FactoryReadAction>(action: A, params: Record<string, unknown>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of `action` with `params`: equal action and params give the same one.

<a id="interface-subscribeFactoryReads"></a>

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:160-163` · function · ×2 files · ×3 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

<a id="interface-FactoryReadAction"></a>

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:24` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAction
```

<a id="interface-FactoryReadAnswers"></a>

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:17-22` · interface · ×1 files · ×1 uses

```ts
export interface FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

<a id="interface-heldFactoryAnswers"></a>

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:155-157` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params.

<a id="interface-FactoryRead"></a>

**`FactoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:27-40` · interface · ×0 files · ×0 uses

```ts
export interface FactoryRead<T>
```

One shared read: its value, its failure and who shows it.

<a id="interface-factoryResource"></a>

**`factoryResource`** · `src/frontend/lib/client/state/factoryReads.ts:150-152` · function · ×0 files · ×0 uses

```ts
export function factoryResource<A extends FactoryReadAction>(action: A, params: Record<string, unknown>): Resource<FactoryReadAnswers[A]>
```

The shared value of one read: equal action and params give the same resource.
