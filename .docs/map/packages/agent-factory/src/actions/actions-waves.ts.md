# `packages/agent-factory/src/actions/actions-waves.ts`

Actions on waves, groups of tasks built on one branch: declare, extend, inspect, retry, change, message, cancel

A wave is reviewed and merged once as a whole; it is given its tasks, or a goal from which its orchestrator agent works them out. The file checks parameters, hands over to the wave steps and shapes the answers. The list action also carries the session overview: waves, orchestrators, plans, agents with their costs, brainstorm and open workspaces.

Consumes:
- The wave domain's steps, one per operation
- The plan's steps, passed into declaring, updating and retrying a wave
- The current release's command line, when this process runs an older release
- The plan nodes of the work graph in the list answer, for the plan rows of its card
- The cross-repository dependencies of a hand-declared wave for goals (`plan-startable.ts`)

Provides:
- The `waves.*` operations of the command line and the agents' tool, removal and the wave's table of agent figures included
- On declaring a wave or adding tasks, the card names the tasks' `files` and `reads` paths that the wave's code lacks; they are never refused
- The overview answer from which a session is drawn, whole or in the parts a caller names

Invariants:
- Declaring and retrying a wave do their work in the current release, the other actions here in the caller's own
- Retrying a plan's wave first brings the plan's target into its central branch; a conflict there that no fix wave of the plan works on blocks the wave and stops the retry

Facts:
- The list action's result type is the full answer, although a call with `parts` gets only those: its card must not assume a part is there
- `waves.add` is a repair action, so the supervisor's `factory` tool leaves it out
- Adding tasks counts as a decision only when it answers a rejection or a block
- Changed requirements go through `waves.update` with a new goal, not through a message
- The full overview is slow on a long session because of the brainstorm; `brief` leaves its content out
- The list card shows finished waves and plans only as counts and leaves draft and parked plans out, so a long history does not fill an agent's context
- The list card has plan rows only when the answer carries a brainstorm; of an answer without `waves` it names the parts instead of a wave count
- `waves.start` with specifications is refused while a goal they link to in another repository has not merged

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](../wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WAVES`](#interface-WAVES) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-waves.ts:50-239` |

<a id="interface-WAVES"></a>

**`WAVES`** · `packages/agent-factory/src/actions/actions-waves.ts:50-239` · constant · ×0 files · ×0 uses

```ts
export const WAVES
```
