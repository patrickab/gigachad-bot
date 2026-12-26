# `packages/agent-factory/src/plan/planner-runner.ts`

`bun planner-runner.ts <primary checkout>`: the planner's detached runner, the main of its job (`plannerJob`,…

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
