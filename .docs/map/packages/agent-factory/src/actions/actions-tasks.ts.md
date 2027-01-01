# `packages/agent-factory/src/actions/actions-tasks.ts`

Actions on single coding tasks: list, inspect, start, message, retry, change, cancel, remove and wait for them

A task is one piece of work an agent codes on its own branch, alone or as part of a wave. The file checks the parameters, hands over to the task and wave steps and shapes the answers for agents. Its wait action lets a caller that gets no notices, such as one outside a Pi session, block until work has finished.

Consumes:
- Task records and their steps, for lone tasks and tasks of a wave
- Workspace records and gate proofs, which the wait action can watch as well
- The CLI of the release a start or retry runs on, when this process runs another one

Provides:
- The `tasks.*` operations of the command line and the agents
- The task listing, whole or with `rows` cut to the fields a list shows
- Reads of a task in pieces that fit one tool answer: one part (brief, messages, checks, files) or one page of its patch
- Reading a task (get, diff, timeline) by its id, the start of it or its key alone; a text that fits several tasks is refused with each of them
- A change of a wave's task, `files` and `reads` included for a pending one, with the given paths that the wave's central branch lacks
- One blocking wait over tasks, waves, proofs and workspaces that names those needing attention

Invariants:
- Get, diff, retry, cancel, message and update take a task by id, or by its wave and key; a key without a wave is taken only by the reading actions get, diff and timeline
- A start does its work in the current release, a retry in the release the task's runner starts from
- A listed row's fields equal those of the full listed task, except `agents`, cut to the coder's tier and model

Facts:
- The large `views/wave-answers.ts` is imported only inside the read of a pending task's brief: every listing is a process of its own
- A refused landing of a watched workspace shows in the wait's text and card tone but not in its `attention` list: an entry there would end a wait whose tasks still run
- A retry's message is sent from the caller's own release, since the other release's CLI would send it as the supervisor's
- A pending task of a wave has no task record yet: cancelling one drops it from the wave, a message to one waits in its coder's pool, and of its parts only the brief can be read
- A message counts as a decision only when it answers a question or a block
- `tasks.update` is a repair action, so the supervisor's `factory` tool leaves it out
- Waiting on a workspace first resumes its interrupted landing or review
- Agent cards show finished tasks of a list only as a count, to keep a long history out of their context
- The card of a row listing shows no tag, since rows carry none
- The default listing holds unfinished tasks, those of waves open or ended within 24 hours, and those outside waves ended within 7 days; `all` gives the history

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/detail-text.ts`](../detail-text.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/diff-pages.ts`](../task/diff-pages.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](../wave/wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TASKS`](#interface-TASKS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-tasks.ts:149-483` |

<a id="interface-TASKS"></a>

**`TASKS`** · `packages/agent-factory/src/actions/actions-tasks.ts:149-483` · constant · ×0 files · ×0 uses

```ts
export const TASKS
```
