# `src/frontend/lib/client/state/factoryReads.ts`

Shares the agent factory's lists of tasks, waves, plans and releases between views and keeps them current.

A read of the agent factory starts a process on the host, which the backend shares at most between equal reads that overlap, so views must not each read for themselves. Views asking for the same list share one value, one running read and one failure. A change notice from the factory leads to a new read only while a view showing the list is visible; the hook `hooks/useFactoryRead.ts` binds this to React.

Consumes:
- The factory's list actions, called through the backend
- The factory's change notices from the live stream
- The answer parser, which rejects answers of an unexpected shape and a wave list lacking a part the read asked for

Provides:
- One shared read per action and parameters, whatever the parameters' order
- The last good answer, kept through failed reads and while nobody watches
- An answer equal as JSON to the held one keeps the held object and notifies no listener
- A refresh that never rejects and settles once a read begun after the call has ended
- A reread of every visibly shown read of one action, without the rest after a notice, for a change the user just made

Invariants:
- A list is read again only through its `refresh`: loading or invalidating the resource directly bypasses the pacing and the recorded failure
- Mounted readers observe notices even while hidden, so a reader that shows again knows whether it missed one
- Wave list reads with different `parts` are different reads and never answer each other

State:
- All reads asked for so far, in module-level maps per action, emptied when the resources are reset

Facts:
- The time of the last good read advances with an equal answer too, but nothing renders for it, so a view that took it during a render holds the older time
- What a view derives from the clock needs its own timer, since an unchanged list renders nothing
- The time is stamped before the answer is stored, so listeners of a new answer already rank it
- The parts of a wave list are typed as optional: a reader handles a part's absence before the first answer and for parts it did not ask
- The shortest rest any visible reader asks for paces the reads after notices
- Calls during a running read share one further read
- A failed read is not repeated by itself: the next notice, a reader that shows again or a refresh does it
- Each read observes the notices separately, because the stream waits per observer and a slow read would hold back the others
- Of a listed task only the fields of `FactoryListedTask` are checked; its other fields may be missing at run time
- The held answers of an action come newest read first, so an entry held by several lists is taken from the freshest

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/brainstormReader.ts`](brainstormReader.ts.md)
- [`src/frontend/lib/client/state/factoryViews.ts`](factoryViews.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](../streams/factoryChanges.ts.md)
- [`src/frontend/lib/client/streams/pacedRuns.ts`](../streams/pacedRuns.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryViews.ts`](factoryViews.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryRead`](#interface-factoryRead) | function | ×4 | ×4 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:163-170` |
| [`FactoryReadAction`](#interface-FactoryReadAction) | type | ×2 | ×4 |  | `src/frontend/lib/client/state/factoryReads.ts:31` |
| [`subscribeFactoryReads`](#interface-subscribeFactoryReads) | function | ×2 | ×4 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:184-187` |
| [`FactoryReadAnswers`](#interface-FactoryReadAnswers) | interface | ×1 | ×1 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:23-29` |
| [`heldFactoryAnswers`](#interface-heldFactoryAnswers) | function | ×1 | ×2 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:178-181` |
| [`refreshShownFactoryReads`](#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:173-175` |
| [`FactoryRead`](#interface-FactoryRead) | interface | ×0 | ×0 | One shared read: its value, its failure and who shows it. | `src/frontend/lib/client/state/factoryReads.ts:34-49` |

<a id="interface-factoryRead"></a>

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:163-170` · function · ×4 files · ×4 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

<a id="interface-FactoryReadAction"></a>

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:31` · type · ×2 files · ×4 uses

```ts
export type FactoryReadAction
```

<a id="interface-subscribeFactoryReads"></a>

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:184-187` · function · ×2 files · ×4 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

<a id="interface-FactoryReadAnswers"></a>

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:23-29` · interface · ×1 files · ×1 uses

```ts
export interface FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

<a id="interface-heldFactoryAnswers"></a>

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:178-181` · function · ×1 files · ×2 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

<a id="interface-refreshShownFactoryReads"></a>

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:173-175` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

<a id="interface-FactoryRead"></a>

**`FactoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:34-49` · interface · ×0 files · ×0 uses

```ts
export interface FactoryRead<T>
```

One shared read: its value, its failure and who shows it.
