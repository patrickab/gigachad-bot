# `agents/contracts/architect-done.ts`

Defines what the architect hands over: decisions, contracts and reading per specification, the plan's commit message.

Here a contract in the data is a named entry of the plan's store that a specification provides or consumes, not the hand-over shape this file defines.

Consumes:
- The shared decision and reading-entry shapes, the landing commit message shape and the hand-over contract type

Provides:
- The `architect_done` hand-over: at least one decision with its reason, per specification the names of the contracts it provides and consumes, the message of the commit that lands the plan, and optionally proposals and goal conflicts
- Per specification an optional `reads`: the folders and files its wave's orchestrator starts with

Facts:
- `commit` is optional in the schema, for stored records, but the receiver's check refuses a missing or invalid one
- The receiver's check (`checkArchitectDone` in agent-factory) also refuses a blank decision, a contract name the plan's store lacks, a conflict goal that is no specification of the brainstorm and a blank or repeated `reads` path
- A `reads` path that does not exist is not refused: the accepted call names it
- That every specification of the plan is listed is asked in a description, not enforced by the schema or that check

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/commit-message.ts`](commit-message.ts.md)
- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ARCHITECT_DONE`](#interface-ARCHITECT_DONE) | constant | ×1 | ×2 |  | `agents/contracts/architect-done.ts:41-45` |
| [`ArchitectDone`](#interface-ArchitectDone) | type | ×1 | ×0 |  | `agents/contracts/architect-done.ts:39` |

<a id="interface-ARCHITECT_DONE"></a>

**`ARCHITECT_DONE`** · `agents/contracts/architect-done.ts:41-45` · constant · ×1 files · ×2 uses

```ts
export const ARCHITECT_DONE: AgentContract<ArchitectDone>
```

<a id="interface-ArchitectDone"></a>

**`ArchitectDone`** · `agents/contracts/architect-done.ts:39` · type · ×1 files · ×0 uses

```ts
export type ArchitectDone
```
