# `src/frontend/lib/client/state/factoryReads.ts`

Shares the agent factory's lists of tasks, waves, plans and releases between views and keeps them current.

A read of the agent factory starts a process on the host, which the backend shares at most between equal reads that overlap, so views must not each read for themselves. Views asking for the same list share one value, one running read and one failure. A change notice from the factory leads to a new read only while a view showing the list is visible; the hook `hooks/useFactoryRead.ts` binds this to React.

Consumes:
- The factory's list actions, called through the backend
- The factory's change notices from the live stream
- The answer parser, which rejects answers of an unexpected shape

Provides:
- One shared read per action and parameters, whatever the parameters' order
- The last good answer, kept through failed reads and while nobody watches
- A refresh that never rejects and settles once a read begun after the call has ended

Invariants:
- A list is read again only through its `refresh`: loading or invalidating the resource directly bypasses the pacing and the recorded failure
- Mounted readers observe notices even while hidden, so a reader that shows again knows whether it missed one

State:
- All reads asked for so far, in module-level maps per action, emptied when the resources are reset

Facts:
- The shortest rest any visible reader asks for paces the reads after notices
- Calls during a running read share one further read
- A failed read is not repeated by itself: the next notice, a reader that shows again or a refresh does it
- Each read observes the notices separately, because the stream waits per observer and a slow read would hold back the others
- Of a listed task only the fields of `FactoryListedTask` are checked; its other fields may be missing at run time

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
