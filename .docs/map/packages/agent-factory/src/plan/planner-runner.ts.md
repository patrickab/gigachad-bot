# `packages/agent-factory/src/plan/planner-runner.ts`

The background process that runs the planner once for a repository and records how the run ended.
Entry: `bun planner-runner.ts <primary checkout>`: the detached planner job

The planner is the agent that sets links between the goals of open plans. This process, started detached and holding the planner job's lock, gives the agent the current graph and its waiting messages, reports the changed plans and records the run's end.

Consumes:
- The recorded planner run and the planner agent (`planner.ts`)
- The graph through the agent's own `graph.get` and the planner's pending pool messages
- The report of changed plans (`notify/planner-report.ts`)

Provides:
- A run recorded as done with the ids of the messages it read, or as failed with its error

Invariants:
- Changed plans are reported before the run's end is recorded, so an ended run has told them or logged why not
- Messages are confirmed only after a done run; a failed run leaves them waiting

Facts:
- A run that cannot fetch the graph or messages fails
- Messages a done run already read but never confirmed (its runner died) are confirmed by the next run
- With no run or an ended one it does nothing

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/planner-report.ts`](../notify/planner-report.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](planner.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runPlannerJob`](#interface-runPlannerJob) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/planner-runner.ts:46-54` |

<a id="interface-runPlannerJob"></a>

**`runPlannerJob`** · `packages/agent-factory/src/plan/planner-runner.ts:46-54` · function · ×0 files · ×0 uses

```ts
export async function runPlannerJob(repo: string): Promise<void>
```
