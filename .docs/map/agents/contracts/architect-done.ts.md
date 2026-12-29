# `agents/contracts/architect-done.ts`

Defines what the architect agent hands over at the end: its decisions and each specification's contracts.

Here a contract in the data is a named entry of the plan's store that a specification provides or consumes, not the hand-over shape this file defines.

Consumes:
- The shared decision shape and the hand-over contract type

Provides:
- The `architect_done` hand-over: at least one decision with its reason, and per specification the names of the contracts it provides and consumes

Facts:
- That every specification of the plan is listed and that named contracts exist is asked in descriptions, not enforced by the schema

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
| [`ARCHITECT_DONE`](#interface-ARCHITECT_DONE) | constant | ×1 | ×2 |  | `agents/contracts/architect-done.ts:22-26` |
| [`ArchitectDone`](#interface-ArchitectDone) | type | ×1 | ×0 |  | `agents/contracts/architect-done.ts:20` |

<a id="interface-ARCHITECT_DONE"></a>

**`ARCHITECT_DONE`** · `agents/contracts/architect-done.ts:22-26` · constant · ×1 files · ×2 uses

```ts
export const ARCHITECT_DONE: AgentContract<ArchitectDone>
```

<a id="interface-ArchitectDone"></a>

**`ArchitectDone`** · `agents/contracts/architect-done.ts:20` · type · ×1 files · ×0 uses

```ts
export type ArchitectDone
```
