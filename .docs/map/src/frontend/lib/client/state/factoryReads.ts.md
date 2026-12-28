# `src/frontend/lib/client/state/factoryReads.ts`

Shares the agent factory's lists of tasks, waves, plans and releases between views and keeps them current.

A read of the agent factory starts a process on the host, which the backend shares at most between equal reads that overlap, so views must not each read for themselves. Views asking for the same list share one value, one running read and one failure. A change notice from the factory leads to a new read only while a view showing the list is visible; the hook `hooks/useFactoryRead.ts` binds this to React.

Consumes:
- The factory's list actions, called through the backend
- The factory's change notices from the live stream, filtered by the declared topics
- The answer parser, which rejects answers of an unexpected shape and a wave list lacking a part the read asked for

Provides:
- One shared read per action and parameters, whatever the parameters' order
- A read that names topics is outdated only by notices holding one, notices without topics and reconnects
- The last good answer, kept through failed reads and while nobody watches
- An answer equal to the held one keeps the held object and notifies no listener
- A refresh that never rejects and settles once a read begun after the call has ended
- A reread of every visibly shown read of one action, without the rest after a notice, for a change the user just made
- The load of a part an answer left out (an ended plan of a brainstorm), which rejects to its caller alone

Invariants:
- A list is read again only through its `refresh`: loading or invalidating the resource directly bypasses the pacing and the recorded failure
- Mounted readers observe notices even while hidden, so a reader that shows again knows whether it missed one
- Wave list reads with different `parts` are different reads and never answer each other

State:
- All reads asked for so far, in module-level maps per action, emptied when the resources are reset

Facts:
- `brainstorm.get` is read through its own reader, which holds loaded texts and plan parts and compares by object identity
- `tasks.list` asked with `rows` is asked for whole tasks once the factory refused the field, until the reads are reset or the page reloads
- A brainstorm's missing texts load after the answer is shown, and a refresh does not wait for them; their failure becomes the read's failure until the next good read
- Loaded parts that arrive during a running read make that read run once more, since they replace the shared value
- The time of the last good read advances with an equal answer too, but nothing renders for it, so a view that took it during a render holds the older time
- What a view derives from the clock needs its own timer, since an unchanged list renders nothing
- The shortest rest any visible reader asks for paces the reads after notices
- Calls during a running read share one further read
- A failed read is not repeated by itself: the next notice, a reader that shows again or a refresh does it
- Each read observes the notices separately, because the stream waits per observer and a slow read would hold back the others
- Of a listed task only its row's fields are checked, which are all its type names
- The held answers of an action come newest read first, so an entry held by several lists is taken from the freshest
- Each read starts a factory process on the host, so a read that bypasses `refresh` or the notices is not paced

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
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryViews.ts`](factoryViews.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryRead`](#interface-factoryRead) | function | ×6 | ×6 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:196-203` |
| [`FactoryReadAction`](#interface-FactoryReadAction) | type | ×2 | ×4 |  | `src/frontend/lib/client/state/factoryReads.ts:16` |
| [`subscribeFactoryReads`](#interface-subscribeFactoryReads) | function | ×2 | ×3 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:217-220` |
| [`FactoryReadAnswers`](#interface-FactoryReadAnswers) | type | ×1 | ×2 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:14` |
| [`heldFactoryAnswers`](#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:211-214` |
| [`refreshShownFactoryReads`](#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:206-208` |
| [`FactoryRead`](#interface-FactoryRead) | interface | ×0 | ×0 | One shared read of a factory list. | `src/frontend/lib/client/state/factoryReads.ts:19-36` |

<a id="interface-factoryRead"></a>

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:196-203` · function · ×6 files · ×6 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

<a id="interface-FactoryReadAction"></a>

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:16` · type · ×2 files · ×4 uses

```ts
export type FactoryReadAction
```

<a id="interface-subscribeFactoryReads"></a>

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:217-220` · function · ×2 files · ×3 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

<a id="interface-FactoryReadAnswers"></a>

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:14` · type · ×1 files · ×2 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

<a id="interface-heldFactoryAnswers"></a>

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:211-214` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

<a id="interface-refreshShownFactoryReads"></a>

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:206-208` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

<a id="interface-FactoryRead"></a>

**`FactoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:19-36` · interface · ×0 files · ×0 uses

```ts
export interface FactoryRead<T>
```

One shared read of a factory list.
