# `packages/agent-factory/src/actions/actions-decisions.ts`

Actions to list a session's decisions and to record one the supervisor took on the owner's behalf

The supervisor is the agent session that runs the factory for the owner, the human. Recording its own rulings lets the owner read and overrule them. The namespace's sentence in the tool description also holds the rule for which questions must go to the owner.

Consumes:
- The decision log of a session, named by parameter or by the calling session

Provides:
- A session's decisions in order, with the notice each one settled, if it settled one
- Recorded decisions with the rejected alternative and an optional wave, task or record they belong to

Invariants:
- Recording declares no cause to settle, otherwise the agents' tool would log the same decision a second time
- The decision and its alternative are each one non-empty line

Facts:
- The escalation rule lives here as prompt text; editing it changes when the supervisor asks the owner
- The prompt text has the supervisor put an escalation in its reply, because no tool for asking the owner is offered
- Both actions are refused as invalid when no session is known

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DECISIONS`](#interface-DECISIONS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-decisions.ts:37-83` |

<a id="interface-DECISIONS"></a>

**`DECISIONS`** · `packages/agent-factory/src/actions/actions-decisions.ts:37-83` · constant · ×0 files · ×0 uses

```ts
export const DECISIONS
```
