# `packages/agent-factory/src/notify/planner-report.ts`

Tells each supervisor of the plans a planner run changed what changed there, why and how to object (contracts…

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportPlannerChanges`](#interface-reportPlannerChanges) | function | ×1 | ×1 | Tells each supervisor of the plans run `run` changed what changed there and why; none changed: tells nobody. `log`: the… | `packages/agent-factory/src/notify/planner-report.ts:157-177` |

<a id="interface-reportPlannerChanges"></a>

**`reportPlannerChanges`** · `packages/agent-factory/src/notify/planner-report.ts:157-177` · function · ×1 files · ×1 uses

```ts
export async function reportPlannerChanges(repo: string, run: string, log: (text: string) => void): Promise<void>
```

Tells each supervisor of the plans run `run` changed what changed there and why; none changed: tells nobody. `log`: the runner's log.
