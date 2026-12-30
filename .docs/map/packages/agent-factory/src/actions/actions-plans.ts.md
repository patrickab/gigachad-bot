# `packages/agent-factory/src/actions/actions-plans.ts`

Actions to start, stop, land and report on approved plans, and to settle their open points

A plan is a set of specifications built by waves, groups of coding tasks, on a central branch. Once the owner approves, finishing it brings the target branch in, proves the result and lands it. The file hands each call to the plan's domain, turns the answer into a card, and tells a session how the push and the after-landing commands ended.

Consumes:
- The plan's store, named `<repository directory>/<plan name>`; starting takes the plan's name, and stopping its record id, with a path in the brainstorm's repository instead
- The plan domain's approval (start and stop), due plans, landing, answer, report and points steps
- Ended landing hooks, for the notices

Provides:
- The start of an approved plan, also for a process of another release
- Without a plan name, the start of every due plan, which the backend's sweep calls too
- The stop of a plan being built: its open waves are cancelled and it is an unapproved plan again
- A landing that answers landed, waiting for a proof, waiting for colliding files, or waiting for a fix wave; other stops are thrown
- The plan by specification with its waves and its standing over all its repositories, optionally as one markdown document
- A read-only cost and quality report for the retrospective
- Points closed, or dropped so they never come back

Invariants:
- `plans.finish` lands through `landPlanStore` (`views/plan-card.ts`), as the wave runner does, so both give the same report and card
- `plans.start` and `plans.stop` have no view, so no agent is offered them
- Other releases and the backend call `plans.start`, so its params and both answers must stay readable for them

Facts:
- A plan lands with the commit message stored in its brainstorm record; without one the landing is refused before the target is merged in, and the plan lands by itself once it is written
- `plans.start` answers a different shape with and without a plan name
- A successful call to finish does not mean the plan landed: the answer's optional fields say what it still waits for
- A wave serving several specifications counts whole in each, so specification costs do not add up to the plan's
- `plans.get` finds nothing for a plan without a store; for an approved one the error says why its start is refused
- A failed push or hook makes a notice that needs an answer; a successful one is a single line

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/detail-text.ts`](../detail-text.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PLANS`](#interface-PLANS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-plans.ts:78-263` |

<a id="interface-PLANS"></a>

**`PLANS`** · `packages/agent-factory/src/actions/actions-plans.ts:78-263` · constant · ×0 files · ×0 uses

```ts
export const PLANS
```
