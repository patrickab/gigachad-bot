# `src/frontend/lib/client/state/factoryReads.ts`

Shares the agent factory's lists of tasks, waves, plans and releases between views and keeps them current.

A read of the agent factory starts a process on the host, which the backend shares at most between equal reads that overlap, so views must not each read for themselves. Views asking for the same list share one value, one running read and one failure. A change notice from the factory leads to a new read only while a view showing the list is visible; the hook `hooks/useFactoryRead.ts` binds this to React.

Consumes:
- The factory's list actions, called through the backend
- The factory's change notices from the live stream, filtered by the declared topics
- The answer parser, which rejects answers of an unexpected shape and a wave list lacking a part the read asked for

Provides:
- One shared read per action and parameters, whatever the parameters' order
- A single unshared read of any checked action, which throws the parser's problem line, for views that hold the answer themselves
- Of the change notices, a read that names topics is outdated only by those holding one of them, those without topics and reconnects
- The last good answer, kept through failed reads and while nobody watches
- An answer equal to the held one keeps the held object, so listeners then hear only of a cleared failure
- A refresh that never rejects and settles once a read begun after the call has ended
- A reread of every visibly shown read of one action, without the rest after a notice, for a change the user just made
- The load of a part an answer left out (an ended plan of a brainstorm), which rejects to its caller alone

Invariants:
- Inside the file a list is loaded only through `refresh`, which runs one read at a time and records the failure
- The list's resource turns off the shared cache's retry of a failed first load, which would read behind `refresh` and leave its recorded failure standing
- Mounted readers observe notices even while hidden, so a reader that shows again knows whether it missed one
- Wave list reads with different `parts` are different reads and never answer each other

State:
- All reads asked for so far, in module-level maps per action, emptied when the resources are reset

Facts:
- A failed read is retried by no timer: it waits for the next notice, a reader that shows again or a refresh
- A read unanswered after 15 s is sent again once by the shared cache over a fresh connection, which drops the first answer; the factory call itself is not aborted
- A first answer the cache drops this way still advances the time of the last good read when it arrives, as that time is stamped inside the read function
- `brainstorm.get` is read through its own reader, which holds the last answer and the loaded plan parts and compares by object identity
- After a brainstorm answer is shown, the changed parts of already loaded plans are loaded again; a refresh does not wait for them, and their failure becomes the read's failure until the next good read
- Loaded parts that arrive during a running read make its request be sent again, since they replace the shared value
- The time of the last good read advances with an equal answer too, but nothing renders for it, so a view that took it during a render holds the older time
- What a view derives from the clock needs its own timer, since an unchanged list renders nothing
- The shortest rest any visible reader asks for paces the reads after notices
- Calls during a running read share one further read
- Each read observes the notices separately, because the stream waits per observer and a slow read would hold back the others
- Of a listed task only its row's fields are checked, which are all its type names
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
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../domain/factoryAnswers.ts.md)
- [`src/frontend/lib/domain/readOneAtATime.ts`](../../domain/readOneAtATime.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryViews.ts`](factoryViews.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryRead`](#interface-factoryRead) | function | ×6 | ×7 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:164-171` |
| [`readFactoryAnswer`](#interface-readFactoryAnswer) | function | ×4 | ×9 | The core's answer; one the parser rejects throws its problem line. | `src/frontend/lib/client/state/factoryReads.ts:51-58` |
| [`subscribeFactoryReads`](#interface-subscribeFactoryReads) | function | ×3 | ×4 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:185-188` |
| [`FactoryReadAction`](#interface-FactoryReadAction) | type | ×2 | ×4 |  | `src/frontend/lib/client/state/factoryReads.ts:17` |
| [`FactoryReadAnswers`](#interface-FactoryReadAnswers) | type | ×1 | ×2 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:15` |
| [`heldFactoryAnswers`](#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:179-182` |
| [`refreshShownFactoryReads`](#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:174-176` |
| [`FactoryRead`](#interface-FactoryRead) | interface | ×0 | ×0 | One shared read of a factory list. | `src/frontend/lib/client/state/factoryReads.ts:20-37` |

<a id="interface-factoryRead"></a>

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:164-171` · function · ×6 files · ×7 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

<a id="interface-readFactoryAnswer"></a>

**`readFactoryAnswer`** · `src/frontend/lib/client/state/factoryReads.ts:51-58` · function · ×4 files · ×9 uses

```ts
export async function readFactoryAnswer<A extends FactoryAnswerAction>(action: A, params: Readonly<Record<string, unknown>>): Promise<FactoryAnswers[A]>
```

The core's answer; one the parser rejects throws its problem line.

<a id="interface-subscribeFactoryReads"></a>

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:185-188` · function · ×3 files · ×4 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

<a id="interface-FactoryReadAction"></a>

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:17` · type · ×2 files · ×4 uses

```ts
export type FactoryReadAction
```

<a id="interface-FactoryReadAnswers"></a>

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:15` · type · ×1 files · ×2 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

<a id="interface-heldFactoryAnswers"></a>

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:179-182` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

<a id="interface-refreshShownFactoryReads"></a>

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:174-176` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

<a id="interface-FactoryRead"></a>

**`FactoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:20-37` · interface · ×0 files · ×0 uses

```ts
export interface FactoryRead<T>
```

One shared read of a factory list.
