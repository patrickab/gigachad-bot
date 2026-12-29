# `agents/contracts/orchestration-done.ts`

Defines how a wave's orchestrator closes a turn: what the wave builds, its decisions and what the owner meets.

A wave is a group of coding tasks planned and landed together; its orchestrator is the agent that plans them.

Consumes:
- The shared keyed decision and audience entry shapes

Provides:
- The `orchestration_done` hand-over: summary, plan_complete, decisions, withdrawn keys, breaking changes and entries marked for the owner or internal

Invariants:
- A closing replaces the earlier one, except decisions and withdrawals, which are changes to those still in force

Facts:
- `plan_complete: true` means a handoff that leaves nothing open no longer wakes the orchestrator, as the field describes
- The refusals named for decisions and withdrawals are for the receiver: the schema does not check them
- At most 2 follow-ups

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ORCHESTRATION_DONE`](#interface-ORCHESTRATION_DONE) | constant | ×1 | ×2 |  | `agents/contracts/orchestration-done.ts:31-37` |
| [`OrchestrationDone`](#interface-OrchestrationDone) | type | ×1 | ×0 |  | `agents/contracts/orchestration-done.ts:29` |

<a id="interface-ORCHESTRATION_DONE"></a>

**`ORCHESTRATION_DONE`** · `agents/contracts/orchestration-done.ts:31-37` · constant · ×1 files · ×2 uses

```ts
export const ORCHESTRATION_DONE: AgentContract<OrchestrationDone>
```

<a id="interface-OrchestrationDone"></a>

**`OrchestrationDone`** · `agents/contracts/orchestration-done.ts:29` · type · ×1 files · ×0 uses

```ts
export type OrchestrationDone
```
