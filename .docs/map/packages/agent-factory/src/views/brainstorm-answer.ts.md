# `packages/agent-factory/src/views/brainstorm-answer.ts`

Builds the brainstorm answer: its records, what each led to as a graph, and the state of its plans, waves and tasks.

A brainstorm is the log of ideas, questions, decisions, plans and specifications behind the work. This gathers everything the factory did for it and hands it to two pure builders: the relation graph shows what each record became and when, the work graph what every plan, wave and task waits for. It serves both the brainstorm action and the wave listing of a session.

Consumes:
- The brainstorm's logs: plan records claim plan stores, and those stores decide which waves belong
- Each plan's status and standing, decided in `plan/plan-standing.ts`
- Wave looks, task records and plan looks for state, time spans and each agent's last recorded fact
- Git, for the titles of merged commits

Provides:
- The answer of `brainstorm.get`, also embedded in `waves.list`

Invariants:
- Every wave of a claimed plan store is included, whatever its age or stage
- The waves of the plan stores are listed once per answer and shared by the status, the standings and both graphs
- A standalone task joins only the relation graph, and only when it is of the brainstorm's repository, belongs to no wave and names records it comes from

Facts:
- Ended waves are looked at afresh too, so its cost grows with all work ever done for the brainstorm; an agent session's summary comes from a cache while its file is unchanged, but the sessions of orchestrators, scouts and reviewers that ran as engine threads are parsed again on each answer
- Commit titles come from one git call per repository; a merged commit no longer in its repository leaves its task without a commit
- An agent of a standalone task gets its parent from the task record
- Every task record is read, since no index names the standalone tasks of a brainstorm
- An unreadable wave of one of its plans fails the answer; one outside its plans is only missing among the other waves

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](tree-input.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`brainstormAnswer`](#interface-brainstormAnswer) | function | ×2 | ×2 |  | `packages/agent-factory/src/views/brainstorm-answer.ts:54-107` |

<a id="interface-brainstormAnswer"></a>

**`brainstormAnswer`** · `packages/agent-factory/src/views/brainstorm-answer.ts:54-107` · function · ×2 files · ×2 uses

```ts
export async function brainstormAnswer(look: BrainstormLook): Promise<BrainstormAnswer>
```
