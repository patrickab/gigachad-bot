# `packages/agent-factory/src/task/task-views.ts`

The task as clients see it (`TaskView`), read from the task's session file, and its timeline.

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/test-slots.ts`](../pool/test-slots.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](../plan/target-sync.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](../wave/wave-wait.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskView`](#interface-TaskView) | interface | ×17 | ×47 | A task as every client sees it. `running`: a live runner holds the task. | `packages/agent-factory/src/task/task-views.ts:29-105` |
| [`readScouts`](#interface-readScouts) | function | ×5 | ×6 | The scouts started for `caller`, oldest first; their sessions from the caller's agent records. | `packages/agent-factory/src/task/task-views.ts:254-264` |
| [`sessionSummary`](#interface-sessionSummary) | function | ×4 | ×4 | The summary of the session (none: empty), parsed again only when its file's size or mtime changed. A finished task's… | `packages/agent-factory/src/task/task-views.ts:222-248` |
| [`refusal`](#interface-refusal) | function | ×3 | ×3 | Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and… | `packages/agent-factory/src/task/task-views.ts:367-396` |
| [`taskLook`](#interface-taskLook) | function | ×3 | ×4 | The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing while… | `packages/agent-factory/src/task/task-views.ts:299-351` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×2 | ×3 | What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded. | `packages/agent-factory/src/task/task-views.ts:133-150` |
| [`TaskActionName`](#interface-TaskActionName) | type | ×2 | ×1 |  | `packages/agent-factory/src/task/task-views.ts:115` |
| [`TaskLook`](#interface-TaskLook) | type | ×2 | ×9 | What `taskLook` answers. | `packages/agent-factory/src/task/task-views.ts:292` |
| [`TimelineEntry`](#interface-TimelineEntry) | interface | ×2 | ×3 | `coder`/`user` data is `{text}`; the others carry the `factory-*` entry's data unchanged. | `packages/agent-factory/src/task/task-views.ts:120-124` |
| [`needsAttention`](#interface-needsAttention) | function | ×2 | ×2 | It rests and waits for someone: every resting state but `done`. | `packages/agent-factory/src/task/task-views.ts:407-409` |
| [`scoutLastFacts`](#interface-scoutLastFacts) | function | ×2 | ×2 | The end of each scout that ended, by agent handle. | `packages/agent-factory/src/task/task-views.ts:267-269` |
| [`taskLastFacts`](#interface-taskLastFacts) | function | ×2 | ×2 | The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends. | `packages/agent-factory/src/task/task-views.ts:272-275` |
| [`taskTimeline`](#interface-taskTimeline) | function | ×2 | ×2 | The entries of the session file's complete lines from byte `since` on; `next` is the end of the last one. | `packages/agent-factory/src/task/task-views.ts:441-459` |
| [`tasksIn`](#interface-tasksIn) | function | ×2 | ×2 | The tasks of `repo` (every repository's without), only those in the tag group `tag` when given. | `packages/agent-factory/src/task/task-views.ts:462-465` |
| [`ScoutRead`](#interface-ScoutRead) | type | ×1 | ×4 | A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its… | `packages/agent-factory/src/task/task-views.ts:251` |
| [`TaskWave`](#interface-TaskWave) | type | ×1 | ×1 | What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed` when… | `packages/agent-factory/src/task/task-views.ts:130` |
| [`TimelineKind`](#interface-TimelineKind) | type | ×1 | ×0 |  | `packages/agent-factory/src/task/task-views.ts:117` |
| [`rests`](#interface-rests) | function | ×1 | ×1 | No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task… | `packages/agent-factory/src/task/task-views.ts:402-404` |
| [`summarize`](#interface-summarize) | function | ×1 | ×1 | The plugin's reducer (`rebuild`), and what no custom entry holds: usage, the coder's last message and the handoff of… | `packages/agent-factory/src/task/task-views.ts:171-203` |
| [`taskSpan`](#interface-taskSpan) | function | ×1 | ×1 | From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open. | `packages/agent-factory/src/task/task-views.ts:280-283` |
| [`TaskRound`](#interface-TaskRound) | interface | ×0 | ×0 | A round of a task and the agents it ran with. | `packages/agent-factory/src/task/task-views.ts:108-112` |

<a id="interface-TaskView"></a>

**`TaskView`** · `packages/agent-factory/src/task/task-views.ts:29-105` · interface · ×17 files · ×47 uses

```ts
export interface TaskView
```

A task as every client sees it. `running`: a live runner holds the task.

<a id="interface-readScouts"></a>

**`readScouts`** · `packages/agent-factory/src/task/task-views.ts:254-264` · function · ×5 files · ×6 uses

```ts
export async function readScouts(caller: AgentCaller): Promise<ScoutRead[]>
```

The scouts started for `caller`, oldest first; their sessions from the caller's agent records.

<a id="interface-sessionSummary"></a>

**`sessionSummary`** · `packages/agent-factory/src/task/task-views.ts:222-248` · function · ×4 files · ×4 uses

```ts
export async function sessionSummary(session: AgentSession): Promise<SessionSummary>
```

The summary of the session (none: empty), parsed again only when its file's size or mtime changed. A finished
task's (`done`, `cancelled`) is kept on disk too: a listing does not read and parse the sessions of every task ever
run again.

<a id="interface-refusal"></a>

**`refusal`** · `packages/agent-factory/src/task/task-views.ts:367-396` · function · ×3 files · ×3 uses

```ts
export function refusal(view: Omit<TaskView, "actions">, action: TaskActionName, wave: TaskWave): FactoryError | null
```

Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and
`TaskView.actions` lists. `wave`: what it reads of its wave. A task of a wave that left `building` takes no
more work but the answer to its question (invariant 2): from its review on, the gates and the reviewer have seen the
wave's branch, and a commit of the task would reach it unseen (or, once merged, be lost). A done task its wave still
counts on (neither merged, cancelled nor removed) is not removed: removed, it would count as cancelled and strand the
tasks waiting for it; `waves.remove` removes it with its wave (`wave` null).

<a id="interface-taskLook"></a>

**`taskLook`** · `packages/agent-factory/src/task/task-views.ts:299-351` · function · ×3 files · ×4 uses

```ts
export async function taskLook(record: TaskRecord, wave: TaskWave): Promise<TaskLook>
```

The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing
while no runner starts it), its wall time by state and its scouts.
`wave`: what it reads of its wave (`TaskWave`).

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `packages/agent-factory/src/task/task-views.ts:133-150` · interface · ×2 files · ×3 uses

```ts
export interface SessionSummary
```

What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded.

<a id="interface-TaskActionName"></a>

**`TaskActionName`** · `packages/agent-factory/src/task/task-views.ts:115` · type · ×2 files · ×1 uses

```ts
export type TaskActionName
```

<a id="interface-TaskLook"></a>

**`TaskLook`** · `packages/agent-factory/src/task/task-views.ts:292` · type · ×2 files · ×9 uses

```ts
export type TaskLook
```

What `taskLook` answers.

<a id="interface-TimelineEntry"></a>

**`TimelineEntry`** · `packages/agent-factory/src/task/task-views.ts:120-124` · interface · ×2 files · ×3 uses

```ts
export interface TimelineEntry
```

`coder`/`user` data is `{text}`; the others carry the `factory-*` entry's data unchanged.

<a id="interface-needsAttention"></a>

**`needsAttention`** · `packages/agent-factory/src/task/task-views.ts:407-409` · function · ×2 files · ×2 uses

```ts
export function needsAttention(view: TaskView): boolean
```

It rests and waits for someone: every resting state but `done`.

<a id="interface-scoutLastFacts"></a>

**`scoutLastFacts`** · `packages/agent-factory/src/task/task-views.ts:267-269` · function · ×2 files · ×2 uses

```ts
export function scoutLastFacts(scouts: readonly ScoutRead[]): [string, string][]
```

The end of each scout that ended, by agent handle.

<a id="interface-taskLastFacts"></a>

**`taskLastFacts`** · `packages/agent-factory/src/task/task-views.ts:272-275` · function · ×2 files · ×2 uses

```ts
export function taskLastFacts({ view, scouts }: TaskLook): Map<string, string>
```

The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends.

<a id="interface-taskTimeline"></a>

**`taskTimeline`** · `packages/agent-factory/src/task/task-views.ts:441-459` · function · ×2 files · ×2 uses

```ts
export async function taskTimeline(record: TaskRecord, since: number): Promise<{ entries: TimelineEntry[]; next: number }>
```

The entries of the session file's complete lines from byte `since` on; `next` is the end of the last one.

<a id="interface-tasksIn"></a>

**`tasksIn`** · `packages/agent-factory/src/task/task-views.ts:462-465` · function · ×2 files · ×2 uses

```ts
export async function tasksIn(repo: string | undefined, tag: string | undefined): Promise<TaskRecord[]>
```

The tasks of `repo` (every repository's without), only those in the tag group `tag` when given.

<a id="interface-ScoutRead"></a>

**`ScoutRead`** · `packages/agent-factory/src/task/task-views.ts:251` · type · ×1 files · ×4 uses

```ts
export type ScoutRead
```

A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its session holds now and its first turn's usage.

<a id="interface-TaskWave"></a>

**`TaskWave`** · `packages/agent-factory/src/task/task-views.ts:130` · type · ×1 files · ×1 uses

```ts
export type TaskWave
```

What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed`
when its wave is gone. `isFinal`: the stage is one the wave rests in for good.

<a id="interface-TimelineKind"></a>

**`TimelineKind`** · `packages/agent-factory/src/task/task-views.ts:117` · type · ×1 files · ×0 uses

```ts
export type TimelineKind
```

<a id="interface-rests"></a>

**`rests`** · `packages/agent-factory/src/task/task-views.ts:402-404` · function · ×1 files · ×1 uses

```ts
export function rests(view: TaskView): boolean
```

No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task
waiting for the factory (`isFactoryTurn`: its wave's reviewer) does not rest.

<a id="interface-summarize"></a>

**`summarize`** · `packages/agent-factory/src/task/task-views.ts:171-203` · function · ×1 files · ×1 uses

```ts
export function summarize(entries: Record<string, unknown>[]): SessionSummary
```

The plugin's reducer (`rebuild`), and what no custom entry holds: usage, the coder's last message and the handoff of
its report, the last message holding a `Handoff` label (neither counts its answer to the commit message ask).

<a id="interface-taskSpan"></a>

**`taskSpan`** · `packages/agent-factory/src/task/task-views.ts:280-283` · function · ×1 files · ×1 uses

```ts
export function taskSpan(view: TaskView): GraphSpan
```

From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open.

<a id="interface-TaskRound"></a>

**`TaskRound`** · `packages/agent-factory/src/task/task-views.ts:108-112` · interface · ×0 files · ×0 uses

```ts
export interface TaskRound
```

A round of a task and the agents it ran with.
