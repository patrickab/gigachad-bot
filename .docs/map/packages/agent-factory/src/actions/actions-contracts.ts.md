# `packages/agent-factory/src/actions/actions-contracts.ts`

Action that changes one part of a plan's contract and tells the waves that work by it

A contract is a written agreement in a plan's store that the coders of its waves work by. Changing it through this action keeps running work informed, and the answer names who was told, who gets it next turn and which finished tasks may need a follow-up.

Consumes:
- One memory-store operation on the contract
- The calling session's id, recorded as the author of the change

Provides:
- A decision card listing the changes and the tasks and orchestrators they reached, and a written document's new version

Facts:
- In a wave with an orchestrator only the orchestrator is told, never its coders directly
- A one-document contract takes only a whole-document write, which needs the version of the text it replaces
- A contract the plan does not hold is created by an add or a whole-document write; an update or retire of one fails

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONTRACTS`](#interface-CONTRACTS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-contracts.ts:12-51` |

<a id="interface-CONTRACTS"></a>

**`CONTRACTS`** · `packages/agent-factory/src/actions/actions-contracts.ts:12-51` · constant · ×0 files · ×0 uses

```ts
export const CONTRACTS
```
