# `src/frontend/lib/client/state/factoryViews.ts`

Declares what each factory view reads: the action, its parameters and the least rest between re-reads.

Keeping all reads in one table lets views with equal action and parameters share one read.

Consumes:
- The factory read actions and the parts of the wave list

Provides:
- The only declarations the shared factory read accepts

Facts:
- A read caused by a factory notice rests at least 10 s before the next one, 30 s for the release status
- `waves.list` is asked with only the parts a view shows

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FACTORY_VIEWS`](#interface-FACTORY_VIEWS) | constant | ×8 | ×12 |  | `src/frontend/lib/client/state/factoryViews.ts:34-63` |
| [`FactoryViewRead`](#interface-FactoryViewRead) | interface | ×2 | ×2 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:23-28` |
| [`SESSION_WAVE_PARTS`](#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:16` |

<a id="interface-FACTORY_VIEWS"></a>

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:34-63` · constant · ×8 files · ×12 uses

```ts
export const FACTORY_VIEWS
```

<a id="interface-FactoryViewRead"></a>

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:23-28` · interface · ×2 files · ×2 uses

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
