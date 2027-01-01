# `packages/agent-factory/src/views/brainstorm-answer.ts`

Builds the brainstorm answer: its records, what each led to as a graph, and the state of its plans, waves and tasks.

A brainstorm is the log of ideas, questions, decisions, plans and specifications behind the work. This gathers everything the factory did for it and hands it to two pure builders: the relation graph shows what each record became and when, the work graph what every plan, wave and task waits for. It serves both the brainstorm action and the wave listing of a session.

Consumes:
- The brainstorm's logs: plan records claim plan stores, and those stores decide which waves belong
- Each plan's status and standing, decided in `plan/plan-standing.ts`
- The waves of the plan stores, of an ended one only the fields kept of it
- Wave looks, the task index, the records of standalone tasks and plan looks for state, slot waits, time spans and each agent's last recorded fact
- The upstreams of each wave that is not final, from `wave/wave-links.ts`
- The gate proof of a wave's base, read only for a wave that may start tasks
- Git, for the titles of merged commits

Provides:
- The answer of `brainstorm.get`, also embedded in `waves.list`

Invariants:
- Every wave of a claimed plan store is included, whatever its age or stage
- The waves of the plan stores are listed once per answer and shared by the status, the standings, the upstreams and both graphs
- No upstream is looked up for a final wave: the lookup reads records and stores on each call, and the answer is polled
- A standalone task joins only the relation graph, and only when it is of the brainstorm's repository, belongs to no wave and names records it comes from
- A change of the kept wave input's shape, or of how a wave's look computes it, raises `WAVE_INPUT_VERSION`; a raised `SNAPSHOT_VERSION` of the session summaries renews the kept inputs by itself
- A wave's input is not kept when a session summary read for it lacked its threads' messages: the input of a final wave would otherwise stay without them
- Building the answer starts no gate proof

State:
- `<factory home>/cache/brainstorm-waves/<wave id>.json`: what the answer takes from a final wave, with its key (version, size and mtime of the wave's log, started tasks without a record); deleting it only costs the next answer time

Facts:
- A final wave is kept only at rest: no runner, every recorded task done or cancelled, no agent active or interrupted; a final wave with a blocked task is looked at on each answer, since a cancel of that task changes it without an entry in the wave's log
- The removal of a task leaves no entry in its wave's log, so the key names the started tasks without a record
- Merged commits' titles and the specifications a wave serves in the relation graph stay out of the kept input: both change without the wave's log
- Nothing here deletes the kept input of a removed wave
- Commit titles come from one git call per repository; a merged commit no longer in its repository leaves its task without a commit
- An agent of a standalone task gets its parent from the task record
- Which tasks are standalone is chosen from the task index: of the task records, this file reads itself only those of the repository's tasks outside a wave
- An unreadable wave of one of its plans fails the answer; an unreadable upstream outside them counts as not built and is named in the reason text

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](tree-input.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](../wave/wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`brainstormAnswer`](#interface-brainstormAnswer) | function | ×2 | ×3 |  | `packages/agent-factory/src/views/brainstorm-answer.ts:130-178` |

<a id="interface-brainstormAnswer"></a>

**`brainstormAnswer`** · `packages/agent-factory/src/views/brainstorm-answer.ts:130-178` · function · ×2 files · ×3 uses

```ts
export async function brainstormAnswer(look: BrainstormLook): Promise<BrainstormAnswer>
```
