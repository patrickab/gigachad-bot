# `packages/agent-factory/src/plan/architect-runner.ts`

Background process that runs one architect turn for a plan, then lets the plan's waiting waves start.
Entry: Architect job: `bun architect-runner.ts <store> <origin or "">`, spawned detached by the plan's approval

The architect is the agent that links a plan's goals and writes the contracts between them before they are built. Approving a plan that asks for one spawns this process; when the turn succeeds it runs the plan's approval again, which declares the waves (units of parallel building work) that were held back.

Consumes:
- Command line: the plan store and the calling session's origin, an empty string for none
- The job lock the spawning side already holds; the job wrapper gives it up at exit
- The plan's full document as markdown, the one `plans.get` shows with `full`
- The graph of open plans as an agent reads `graph.get`, which the architect's brief shows

Provides:
- At most one architect turn per start, and none when the store's architect is no longer pending
- The approval run after a done turn, without which the held-back waves stay undeclared until something else runs the approval

Facts:
- A failed turn is not retried here: the process fails, and the next run of the plan's approval starts a new one
- The plan document and graph text are built here because the views and actions lie above the plan tier

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](graph.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runArchitectJob`](#interface-runArchitectJob) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/architect-runner.ts:19-29` |

<a id="interface-runArchitectJob"></a>

**`runArchitectJob`** · `packages/agent-factory/src/plan/architect-runner.ts:19-29` · function · ×0 files · ×0 uses

```ts
export async function runArchitectJob(store: string, origin: string | null): Promise<void>
```
