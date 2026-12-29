# `agents/contracts/planner-done.ts`

Defines what the planner agent hands over: its changes to the links between open plans and what it left open.

Consumes:
- The hand-over contract type

Provides:
- The `planner_done` hand-over: a summary, proposals it did not or may not carry out, and contradicting goals for the owner to settle

Facts:
- That goal ids are specifications of the repository's brainstorm is not checked by the schema

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PLANNER_DONE`](#interface-PLANNER_DONE) | constant | ×1 | ×2 |  | `agents/contracts/planner-done.ts:19-23` |
| [`PlannerDone`](#interface-PlannerDone) | type | ×1 | ×0 |  | `agents/contracts/planner-done.ts:17` |

<a id="interface-PLANNER_DONE"></a>

**`PLANNER_DONE`** · `agents/contracts/planner-done.ts:19-23` · constant · ×1 files · ×2 uses

```ts
export const PLANNER_DONE: AgentContract<PlannerDone>
```

<a id="interface-PlannerDone"></a>

**`PlannerDone`** · `agents/contracts/planner-done.ts:17` · type · ×1 files · ×0 uses

```ts
export type PlannerDone
```
