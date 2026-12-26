# `src/frontend/lib/client/state/factoryViews.ts`

What each view reads of the factory (contract factory-read-client): per read the action, the params built from the…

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
| [`FACTORY_VIEWS`](#interface-FACTORY_VIEWS) | constant | ×8 | ×11 |  | `src/frontend/lib/client/state/factoryViews.ts:34-63` |
| [`FactoryViewRead`](#interface-FactoryViewRead) | interface | ×2 | ×2 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:23-28` |
| [`SESSION_WAVE_PARTS`](#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:16` |

<a id="interface-FACTORY_VIEWS"></a>

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:34-63` · constant · ×8 files · ×11 uses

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
