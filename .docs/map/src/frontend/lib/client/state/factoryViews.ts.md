# `src/frontend/lib/client/state/factoryViews.ts`

Declares what each factory view reads: the action, its parameters, the rest between re-reads and the notice topics.

Keeping all reads in one table lets views with equal action and parameters share one read.

Consumes:
- The factory read actions, the parts of the wave list and the notice topics

Provides:
- The only declarations the shared factory read accepts

Invariants:
- Declarations of equal action and params name equal topics: the shared read follows those of the first

Facts:
- A read caused by a factory notice rests at least 10 s before the next one, 30 s for the release status and a session's agents; a view can skip the rest through the read hook, as the release indicator does
- Only the release status names a topic (`release`); the other reads are outdated by every notice
- `release.status` is read without a `repo`: the factory then takes the directory its command line runs in, so no path of one machine is written into the frontend
- `waves.list` is asked with only the parts a view shows; the agent window asks for one wave or plan whole
- Board, phone and fast lane ask for rows

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](../streams/factoryChanges.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FACTORY_VIEWS`](#interface-FACTORY_VIEWS) | constant | ×8 | ×14 |  | `src/frontend/lib/client/state/factoryViews.ts:40-72` |
| [`FactoryViewRead`](#interface-FactoryViewRead) | interface | ×2 | ×2 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:22-29` |
| [`SESSION_WAVE_PARTS`](#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:16` |

<a id="interface-FACTORY_VIEWS"></a>

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:40-72` · constant · ×8 files · ×14 uses

```ts
export const FACTORY_VIEWS
```

<a id="interface-FactoryViewRead"></a>

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:22-29` · interface · ×2 files · ×2 uses

```ts
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction>
```

One read a view declares in `FACTORY_VIEWS`.

<a id="interface-SESSION_WAVE_PARTS"></a>

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/state/factoryViews.ts:16` · constant · ×1 files · ×1 uses

```ts
export const SESSION_WAVE_PARTS
```

The parts of `waves.list` a session's readers show.
