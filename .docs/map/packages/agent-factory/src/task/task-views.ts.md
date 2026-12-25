# `packages/agent-factory/src/task/task-views.ts`

Builds the view of a task that clients see: state, usage, timeline and the actions it accepts now.

Listings, dashboards and agents ask what a task is doing. The answer is read from the task's session log, its live runners and its scouts (read-only helper agents), and includes which actions the factory would accept. The same check that lists an action also refuses it when someone tries it.

Consumes:
- The task's session log, transcripts of engine threads and scout records
- The core budget and the pi-slot queue, for what the task's runner waits for
- What the caller read of the task's wave: stage, whether it is final, whether it starts tasks now and its review usage

Provides:
- The full task view with usage, last message, failure, review, notes and time spent
- One refusal check per task action, thrown by the action's handler and used to list allowed actions
- A timeline read from an opaque cursor, a thread coder's messages merged into it by time
- The handoff text a coder left in its report
- The one cache of what a session's entries say, for any agent's session; a reader that needs more than the summary extends it under a cache suffix of its own
- Which tasks the default listing holds, judged from the record first and the session's summary only where the record leaves it open, never from a built view

Invariants:
- Runner liveness is read before the session state; the other way round a task that just finished looks interrupted
- While a task's wave is in a stage that starts no tasks (neither orchestrating nor building) or its record is gone, its retry and message actions are refused, except the answer to an open question
- A done task cannot be removed while its wave still counts on it, else tasks waiting for it never start
- A session with engine threads that is not final is never answered from a stored summary: it grows without its file changing
- The timeline cursor is the log's byte offset plus 2^32 per thread entry read, so a Pi session's cursor is its byte offset

State:
- Up to 500 session summaries are kept in memory, reused while the file's size and time are unchanged
- Summaries of finished tasks, and of every session without engine threads whose file was unchanged for five minutes, are cached in `<factoryHome>/cache/sessions/`

Facts:
- Any change of the summary's shape, or of what another reader adds to it, needs a new `SNAPSHOT_VERSION`, else old disk caches are answered as current
- A summary answered from the disk cache is not put into the in-memory one
- The answer to the commit message ask is not counted as the coder's last message
- The handoff is the text after the last line labelled `Handoff`; its time stays that of the first report, until a report with an empty handoff clears both
- In the task view a null usage means unknown, not zero; in a session summary it means that no model call was recorded
- The wave is handed in by the caller because this tier must not read it itself; which stages start tasks is decided in the wave tier, not here
- The 7 days a finished task outside waves stays listed must cover the window of the app's Plans tab (`RECENT_DAYS` in `fastLaneCards.ts`)
- A thread takes the factory's `custom_message`s as user text; the timeline cuts them out so it shows what a Pi coder's does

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
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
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
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](../wave/wave-wait.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskView`](#interface-TaskView) | interface | ×17 | ×56 | A task as every client sees it. `running`: a live runner holds the task. | `packages/agent-factory/src/task/task-views.ts:33-109` |
| [`readScouts`](#interface-readScouts) | function | ×5 | ×6 | The scouts started for `caller`, oldest first; their sessions from the caller's agent records. | `packages/agent-factory/src/task/task-views.ts:292-306` |
| [`TaskLook`](#interface-TaskLook) | type | ×3 | ×10 | What `taskLook` answers. | `packages/agent-factory/src/task/task-views.ts:334` |
| [`refusal`](#interface-refusal) | function | ×3 | ×3 | Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and… | `packages/agent-factory/src/task/task-views.ts:417-446` |
| [`sessionSummary`](#interface-sessionSummary) | function | ×3 | ×3 | The summary of the session (none: empty), from `cachedSummary`. | `packages/agent-factory/src/task/task-views.ts:243-245` |
| [`taskLook`](#interface-taskLook) | function | ×3 | ×6 | The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing while… | `packages/agent-factory/src/task/task-views.ts:341-395` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×2 | ×3 | What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded. | `packages/agent-factory/src/task/task-views.ts:138-159` |
| [`TaskActionName`](#interface-TaskActionName) | type | ×2 | ×1 |  | `packages/agent-factory/src/task/task-views.ts:119` |
| [`TaskWave`](#interface-TaskWave) | type | ×2 | ×4 | What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed` when… | `packages/agent-factory/src/task/task-views.ts:135` |
| [`TimelineEntry`](#interface-TimelineEntry) | interface | ×2 | ×3 | `coder`/`user` data is `{text}`; the others carry the `factory-*` entry's data unchanged. | `packages/agent-factory/src/task/task-views.ts:124-128` |
| [`needsAttention`](#interface-needsAttention) | function | ×2 | ×2 | It rests and waits for someone: every resting state but `done`. | `packages/agent-factory/src/task/task-views.ts:457-459` |
| [`scoutLastFacts`](#interface-scoutLastFacts) | function | ×2 | ×2 | The end of each scout that ended, by agent handle. | `packages/agent-factory/src/task/task-views.ts:309-311` |
| [`summarize`](#interface-summarize) | function | ×2 | ×2 | The plugin's reducer (`rebuild`), and what no custom entry holds: usage, the coder's last message and the handoff of… | `packages/agent-factory/src/task/task-views.ts:190-230` |
| [`taskLastFacts`](#interface-taskLastFacts) | function | ×2 | ×2 | The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends. | `packages/agent-factory/src/task/task-views.ts:314-317` |
| [`taskTimeline`](#interface-taskTimeline) | function | ×2 | ×2 | The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them. | `packages/agent-factory/src/task/task-views.ts:543-550` |
| [`tasksIn`](#interface-tasksIn) | function | ×2 | ×2 | The tasks of `repo` (every repository's without), only those in the tag group `tag` when given. | `packages/agent-factory/src/task/task-views.ts:573-576` |
| [`ScoutRead`](#interface-ScoutRead) | type | ×1 | ×4 | A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its… | `packages/agent-factory/src/task/task-views.ts:289` |
| [`TimelineKind`](#interface-TimelineKind) | type | ×1 | ×0 |  | `packages/agent-factory/src/task/task-views.ts:121` |
| [`cachedSummary`](#interface-cachedSummary) | function | ×1 | ×1 | What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when its file's size or… | `packages/agent-factory/src/task/task-views.ts:255-286` |
| [`currentTasks`](#interface-currentTasks) | function | ×1 | ×1 | Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within… | `packages/agent-factory/src/task/task-views.ts:556-560` |
| [`lastActivity`](#interface-lastActivity) | function | ×1 | ×1 | When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of… | `packages/agent-factory/src/task/task-views.ts:401-407` |
| [`rests`](#interface-rests) | function | ×1 | ×1 | No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task… | `packages/agent-factory/src/task/task-views.ts:452-454` |
| [`taskSpan`](#interface-taskSpan) | function | ×1 | ×1 | From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open. | `packages/agent-factory/src/task/task-views.ts:322-325` |
| [`TaskRound`](#interface-TaskRound) | interface | ×0 | ×0 | A round of a task and the agents it ran with. | `packages/agent-factory/src/task/task-views.ts:112-116` |

<a id="interface-TaskView"></a>

**`TaskView`** · `packages/agent-factory/src/task/task-views.ts:33-109` · interface · ×17 files · ×56 uses

```ts
export interface TaskView
```

A task as every client sees it. `running`: a live runner holds the task.

<a id="interface-readScouts"></a>

**`readScouts`** · `packages/agent-factory/src/task/task-views.ts:292-306` · function · ×5 files · ×6 uses

```ts
export async function readScouts(caller: AgentCaller): Promise<ScoutRead[]>
```

The scouts started for `caller`, oldest first; their sessions from the caller's agent records.

<a id="interface-TaskLook"></a>

**`TaskLook`** · `packages/agent-factory/src/task/task-views.ts:334` · type · ×3 files · ×10 uses

```ts
export type TaskLook
```

What `taskLook` answers.

<a id="interface-refusal"></a>

**`refusal`** · `packages/agent-factory/src/task/task-views.ts:417-446` · function · ×3 files · ×3 uses

```ts
export function refusal(view: Omit<TaskView, "actions">, action: TaskActionName, wave: TaskWave): FactoryError | null
```

Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and
`TaskView.actions` lists. `wave`: what it reads of its wave. A task of a wave that no longer starts tasks takes
no more work but the answer to its question (invariant 2): from its review on, the gates and the reviewer have seen the
wave's central branch, and a commit of the task would reach it unseen (or, once merged, be lost). A done task its wave still
counts on (neither merged, cancelled nor removed) is not removed: removed, it would count as cancelled and strand the
tasks waiting for it; `waves.remove` removes it with its wave (`wave` null).

<a id="interface-sessionSummary"></a>

**`sessionSummary`** · `packages/agent-factory/src/task/task-views.ts:243-245` · function · ×3 files · ×3 uses

```ts
export async function sessionSummary(session: AgentSession): Promise<SessionSummary>
```

The summary of the session (none: empty), from `cachedSummary`.

<a id="interface-taskLook"></a>

**`taskLook`** · `packages/agent-factory/src/task/task-views.ts:341-395` · function · ×3 files · ×6 uses

```ts
export async function taskLook(record: TaskRecord, wave: TaskWave): Promise<TaskLook>
```

The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing
while no runner starts it), its wall time by state and its scouts.
`wave`: what it reads of its wave (`TaskWave`).

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `packages/agent-factory/src/task/task-views.ts:138-159` · interface · ×2 files · ×3 uses

```ts
export interface SessionSummary
```

What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded.

<a id="interface-TaskActionName"></a>

**`TaskActionName`** · `packages/agent-factory/src/task/task-views.ts:119` · type · ×2 files · ×1 uses

```ts
export type TaskActionName
```

<a id="interface-TaskWave"></a>

**`TaskWave`** · `packages/agent-factory/src/task/task-views.ts:135` · type · ×2 files · ×4 uses

```ts
export type TaskWave
```

What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed`
when its wave is gone. `isFinal`: the stage is one the wave rests in for good. `startsTasks`: the wave starts and runs
tasks at its stage.

<a id="interface-TimelineEntry"></a>

**`TimelineEntry`** · `packages/agent-factory/src/task/task-views.ts:124-128` · interface · ×2 files · ×3 uses

```ts
export interface TimelineEntry
```

`coder`/`user` data is `{text}`; the others carry the `factory-*` entry's data unchanged.

<a id="interface-needsAttention"></a>

**`needsAttention`** · `packages/agent-factory/src/task/task-views.ts:457-459` · function · ×2 files · ×2 uses

```ts
export function needsAttention(view: TaskView): boolean
```

It rests and waits for someone: every resting state but `done`.

<a id="interface-scoutLastFacts"></a>

**`scoutLastFacts`** · `packages/agent-factory/src/task/task-views.ts:309-311` · function · ×2 files · ×2 uses

```ts
export function scoutLastFacts(scouts: readonly ScoutRead[]): [string, string][]
```

The end of each scout that ended, by agent handle.

<a id="interface-summarize"></a>

**`summarize`** · `packages/agent-factory/src/task/task-views.ts:190-230` · function · ×2 files · ×2 uses

```ts
export function summarize(entries: Record<string, unknown>[]): SessionSummary
```

The plugin's reducer (`rebuild`), and what no custom entry holds: usage, the coder's last message and the handoff of
its report, the last message holding a `Handoff` label (neither counts its answer to the commit message ask).

<a id="interface-taskLastFacts"></a>

**`taskLastFacts`** · `packages/agent-factory/src/task/task-views.ts:314-317` · function · ×2 files · ×2 uses

```ts
export function taskLastFacts({ view, scouts }: TaskLook): Map<string, string>
```

The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends.

<a id="interface-taskTimeline"></a>

**`taskTimeline`** · `packages/agent-factory/src/task/task-views.ts:543-550` · function · ×2 files · ×2 uses

```ts
export async function taskTimeline(record: TaskRecord, since: number): Promise<{ entries: TimelineEntry[]; next: number }>
```

The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them.

<a id="interface-tasksIn"></a>

**`tasksIn`** · `packages/agent-factory/src/task/task-views.ts:573-576` · function · ×2 files · ×2 uses

```ts
export async function tasksIn(repo: string | undefined, tag: string | undefined): Promise<TaskRecord[]>
```

The tasks of `repo` (every repository's without), only those in the tag group `tag` when given.

<a id="interface-ScoutRead"></a>

**`ScoutRead`** · `packages/agent-factory/src/task/task-views.ts:289` · type · ×1 files · ×4 uses

```ts
export type ScoutRead
```

A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its session holds now and its first turn's usage.

<a id="interface-TimelineKind"></a>

**`TimelineKind`** · `packages/agent-factory/src/task/task-views.ts:121` · type · ×1 files · ×0 uses

```ts
export type TimelineKind
```

<a id="interface-cachedSummary"></a>

**`cachedSummary`** · `packages/agent-factory/src/task/task-views.ts:255-286` · function · ×1 files · ×1 uses

```ts
export async function cachedSummary<Summary extends SessionSummary>(session: AgentSession, cacheSuffix: string, summarizeEntries: (entries: Record<string, unknown>[]) => Summary): Promise<Summary>
```

What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when its file's size or
mtime changed. That of a finished task (`done`, `cancelled`) or of a file at rest is kept on disk too, so a new
process does not parse every session ever run: `cache/sessions/<file name><cacheSuffix>`, one suffix per
`summarizeEntries`. Its result must survive JSON; a changed shape raises `SNAPSHOT_VERSION`.

<a id="interface-currentTasks"></a>

**`currentTasks`** · `packages/agent-factory/src/task/task-views.ts:556-560` · function · ×1 files · ×1 uses

```ts
export async function currentTasks(records: readonly TaskRecord[], listedWaveIds: ReadonlySet<string>): Promise<TaskRecord[]>
```

Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within `RECENT_TASKS_MS`.

<a id="interface-lastActivity"></a>

**`lastActivity`** · `packages/agent-factory/src/task/task-views.ts:401-407` · function · ×1 files · ×1 uses

```ts
export async function lastActivity(session: AgentSession, threadActivityAt: string | null): Promise<number | null>
```

When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of
a session with engine threads, whose work is in their transcripts, `threadActivityAt` (its summary's).

<a id="interface-rests"></a>

**`rests`** · `packages/agent-factory/src/task/task-views.ts:452-454` · function · ×1 files · ×1 uses

```ts
export function rests(view: TaskView): boolean
```

No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task
waiting for the factory (`isFactoryTurn`: its wave's reviewer) does not rest.

<a id="interface-taskSpan"></a>

**`taskSpan`** · `packages/agent-factory/src/task/task-views.ts:322-325` · function · ×1 files · ×1 uses

```ts
export function taskSpan(view: TaskView): GraphSpan
```

From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open.

<a id="interface-TaskRound"></a>

**`TaskRound`** · `packages/agent-factory/src/task/task-views.ts:112-116` · interface · ×0 files · ×0 uses

```ts
export interface TaskRound
```

A round of a task and the agents it ran with.
