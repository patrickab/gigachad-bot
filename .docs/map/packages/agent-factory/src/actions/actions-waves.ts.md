# `packages/agent-factory/src/actions/actions-waves.ts`

Actions on waves, groups of tasks built on one branch: declare, extend, inspect, retry, change, message, cancel

A wave is reviewed and merged once as a whole; it is given its tasks, or a goal from which its orchestrator agent works them out. The file checks the parameters, hands over to the wave steps and shapes the answers. The list action also carries the session overview: tree, costs, agents and brainstorm.

Consumes:
- The wave domain's steps, one per operation
- The plan's steps, passed into declaring, updating and retrying a wave
- The current release's CLI, when this process runs an older release
- The plan nodes of the work graph the list answer carries, for its card's plan rows

Provides:
- Every wave operation the command line and agents use
- The overview answer that interfaces draw a session from

Invariants:
- Declaring and retrying a wave do their work in the current release, every other action in the caller's own
- Retrying a plan's wave first brings the plan's target into its central branch; a conflict there blocks the wave and stops the retry

Facts:
- Adding tasks is a repair action, so the supervisor's tool does not offer it; it counts as a decision only when it answers a block
- Changed requirements go through the update action with a new goal, not through a message
- The full overview is slow on a long session because of the brainstorm; the brief flag leaves its content out
- Agents see finished waves and plans only as counts and draft plans not at all
- The list card has plan rows only when the call names an origin with a brainstorm and is not brief

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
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

- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WAVES`](#interface-WAVES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/actions-waves.ts:42-215` |

<a id="interface-WAVES"></a>

**`WAVES`** · `packages/agent-factory/src/actions/actions-waves.ts:42-215` · constant · ×1 files · ×1 uses

```ts
export const WAVES
```
