# `packages/agent-factory/src/actions/actions-figures.ts`

Action that exports the factory's figures on finished waves, agents, reviews and gates as rows for programs

Consumes:
- The figures export of the statistics (`stats/figures-export.ts`)

Provides:
- `figures.export`: one row per finished wave, task, agent, review, workspace review, gate run and message between agents, all or from a given time
- Row keys that stay the same in later exports; a null or absent figure means unknown, never 0

Facts:
- The action has no view, so no agent is offered it
- A message's row changes until it is settled and, for a question, answered; the pools forget a settled one after 30 days

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/stats/figures-export.ts`](../stats/figures-export.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FIGURES`](#interface-FIGURES) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-figures.ts:6-26` |

<a id="interface-FIGURES"></a>

**`FIGURES`** · `packages/agent-factory/src/actions/actions-figures.ts:6-26` · constant · ×0 files · ×0 uses

```ts
export const FIGURES
```
