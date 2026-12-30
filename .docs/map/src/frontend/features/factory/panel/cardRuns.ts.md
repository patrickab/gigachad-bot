# `src/frontend/features/factory/panel/cardRuns.ts`

Runs the owner's actions on a factory card and keeps a failure's message with that card

Consumes:
- The action to run, as any promise

Provides:
- Whether an action succeeded, and per card the last failure until it is dismissed or a later action succeeds
- Dropping the messages of cards that are gone

State:
- The messages by card id, in the hook of each component that uses it

Facts:
- Failures are returned as a `false` result, never thrown to the caller

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../pi/session-page/Orchestrators.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCardRuns`](#interface-useCardRuns) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/cardRuns.ts:15-39` |
| [`CardRuns`](#interface-CardRuns) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/cardRuns.ts:7-13` |

<a id="interface-useCardRuns"></a>

**`useCardRuns`** · `src/frontend/features/factory/panel/cardRuns.ts:15-39` · function · ×3 files · ×3 uses

```ts
export function useCardRuns(): CardRuns
```

<a id="interface-CardRuns"></a>

**`CardRuns`** · `src/frontend/features/factory/panel/cardRuns.ts:7-13` · interface · ×0 files · ×0 uses

```ts
export interface CardRuns
```
