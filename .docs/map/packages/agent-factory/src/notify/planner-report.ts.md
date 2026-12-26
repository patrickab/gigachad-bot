# `packages/agent-factory/src/notify/planner-report.ts`

Tells the supervisor of each plan a planner run changed what changed there, why and how to object (contract…

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/plan-messages.ts`](plan-messages.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportPlannerChanges`](#interface-reportPlannerChanges) | function | ×1 | ×1 | Tells the supervisor of each plan that run `run` changed what changed there and why; none changed: tells nobody. `log`:… | `packages/agent-factory/src/notify/planner-report.ts:140-148` |

<a id="interface-reportPlannerChanges"></a>

**`reportPlannerChanges`** · `packages/agent-factory/src/notify/planner-report.ts:140-148` · function · ×1 files · ×1 uses

```ts
export async function reportPlannerChanges(repo: string, run: string, log: (text: string) => void): Promise<void>
```

Tells the supervisor of each plan that run `run` changed what changed there and why; none changed: tells nobody. `log`: the runner's log.
