# `packages/agent-factory/src/task/task-views.ts`

Builds the view of a task that clients see: state, usage, timeline and the actions it accepts now.

Listings, dashboards and agents ask what a task is doing. The answer is read from the task's session log, its live runners and its scouts (read-only helper agents), and includes which actions the factory would accept. The same check that lists an action also refuses it when someone tries it.

Consumes:
- The task's session log, transcripts of engine threads and scout records
- The coder's hand-over entries in the log, read and worded by `hand-over-text.ts`; its prose is not searched for one
- Whether the task's launch is still under way, when no runner holds it yet
- The core budget and the pi-slot queue, for what the task's runner waits for
- What the caller read of the task's wave: stage, whether it is final, whether it starts tasks now and its review usage
- The activity marker of a session's engine threads, whose mtime tells that they had news

Provides:
- The full task view with usage, last message, failure, review, notes and time spent
- A task counts as running while a live runner holds it or its launch is under way
- One refusal check per task action, thrown by the action's handler and used to list allowed actions
- A timeline read from an opaque cursor, a thread coder's messages merged into it by time
- The coder's hand-over in force as Markdown beside its last message, which is the later of its last written message and its last hand-over
- The answer the coder gave last to each finding, over all its hand-overs
- The one cache of what a session's entries say, for any agent's session; a reader that needs more than the summary extends it under a cache suffix of its own
- Whether a read summarized a session without its threads' messages, so that a caller does not keep what it built from it
- Which tasks the default listing holds, judged from the record first and the session's summary only where the record leaves it open, never from a built view
- Whether the hand-over in force leaves something open: open points, unfinished work or a finding not answered as fixed; true without a hand-over

Invariants:
- The launch is read before the runners and the runners before the session state: the lock goes from the launching process to the runner, and the other way round a task that just started or finished looks interrupted
- While a task's wave is in a stage that starts no tasks (neither orchestrating nor building) or its record is gone, its retry and message actions are refused, except the answer to an open question
- A done task cannot be removed while its wave still counts on it, else tasks waiting for it never start
- The summary of a session with engine threads that is not final is reused only while its file, threads and activity marker are unchanged, and for at most 60 s, unless it was read after five minutes of stillness and its task, if any, rests; without a marker it is read on every look
- The timeline cursor is the log's byte offset plus 2^32 per thread entry read, so a Pi session's cursor is its byte offset
- A summary read while the engine was unreachable is never kept, in memory or on disk
- The file and the marker are looked at before the entries are read, so news during the read makes the next look read again

State:
- Up to 500 session summaries are kept in memory with the file, threads and marker they were read at
- Summaries of finished tasks, of sessions without engine threads whose file was unchanged for five minutes, and of every thread session with a marker are cached in `<factoryHome>/cache/sessions/`, so that the short `factory` processes find them

Facts:
- In the timeline a hand-over is not passed on as stored: it appears as a `coder` entry with its Markdown text
- Any change of the summary's shape, or of what another reader adds to it, needs a new `SNAPSHOT_VERSION`, else old disk caches are answered as current
- A summary answered from the disk cache is not put into the in-memory one
- The answer to the commit message ask is not counted as the coder's last message; a thread's transcript repeats the factory's ask as a user message, which must not end that exclusion
- A question of the coder clears the hand-over in force until it hands over again, so that a report from before the question does not stand for the final one; the findings' answers stay
- The hand-over's time stays that of the first one since the last question
- A coder that never calls `coder_done` has no hand-over, only its last message
- In the task view a null usage means unknown, not zero; in a session summary it means that no model call was recorded
- The wave is handed in by the caller because this tier must not read it itself; which stages start tasks is decided in the wave tier, not here
- The 7 days a finished task outside waves stays listed must cover the window of the app's Plans tab (`RECENT_DAYS` in `fastLaneCards.ts`)
- A thread takes the factory's `custom_message`s as user text; the timeline cuts them out so it shows what a Pi coder's does
- A timeline poll reads the session's whole threads each time: only summaries are cached

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](findings.ts.md)
- [`packages/agent-factory/src/task/hand-over-text.ts`](hand-over-text.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](../wave/wave-wait.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionSummary`](#interface-sessionSummary) | function | ×7 | ×7 | The summary of the session (none: empty), from `cachedSummary`. | `packages/agent-factory/src/task/task-views.ts:192-194` |
| [`readScouts`](#interface-readScouts) | function | ×5 | ×6 | The scouts started for `caller`, oldest first; their sessions from the caller's agent records. | `packages/agent-factory/src/task/task-views.ts:270-284` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×3 | ×5 | What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded. | `packages/agent-factory/src/task/task-views.ts:46-75` |
| [`TaskLook`](#interface-TaskLook) | type | ×3 | ×10 | What `taskLook` answers. | `packages/agent-factory/src/task/task-views.ts:312` |
| [`refusal`](#interface-refusal) | function | ×3 | ×3 | Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and… | `packages/agent-factory/src/task/task-views.ts:397-426` |
| [`taskLook`](#interface-taskLook) | function | ×3 | ×6 | The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing while… | `packages/agent-factory/src/task/task-views.ts:319-375` |
| [`TaskWave`](#interface-TaskWave) | type | ×2 | ×4 | What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed` when… | `packages/agent-factory/src/task/task-views.ts:43` |
| [`needsAttention`](#interface-needsAttention) | function | ×2 | ×2 | It rests and waits for someone: every resting state but `done`. | `packages/agent-factory/src/task/task-views.ts:437-439` |
| [`scoutLastFacts`](#interface-scoutLastFacts) | function | ×2 | ×2 | The end of each scout that ended, by agent handle. | `packages/agent-factory/src/task/task-views.ts:287-289` |
| [`summarize`](#interface-summarize) | function | ×2 | ×2 | The plugin's reducer (`rebuild`), and what it leaves out: usage, the coder's last message (its answer to the commit… | `packages/agent-factory/src/task/task-views.ts:91-145` |
| [`taskLastFacts`](#interface-taskLastFacts) | function | ×2 | ×2 | The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends. | `packages/agent-factory/src/task/task-views.ts:292-295` |
| [`taskTimeline`](#interface-taskTimeline) | function | ×2 | ×3 | The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them. | `packages/agent-factory/src/task/task-views.ts:531-538` |
| [`tasksIn`](#interface-tasksIn) | function | ×2 | ×2 | The tasks of `repo` (every repository's without), only those in the tag group `tag` when given. | `packages/agent-factory/src/task/task-views.ts:561-566` |
| [`trackSummaryReads`](#interface-trackSummaryReads) | function | ×2 | ×2 | What `read` answers. `isComplete`: false when a session it summarized lacks its threads' messages, the engine being… | `packages/agent-factory/src/task/task-views.ts:185-189` |
| [`ScoutRead`](#interface-ScoutRead) | type | ×1 | ×5 | A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its… | `packages/agent-factory/src/task/task-views.ts:267` |
| [`cachedSummary`](#interface-cachedSummary) | function | ×1 | ×1 | What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when the session… | `packages/agent-factory/src/task/task-views.ts:231-264` |
| [`currentTasks`](#interface-currentTasks) | function | ×1 | ×1 | Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within… | `packages/agent-factory/src/task/task-views.ts:544-548` |
| [`lastActivity`](#interface-lastActivity) | function | ×1 | ×1 | When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of… | `packages/agent-factory/src/task/task-views.ts:381-387` |
| [`rests`](#interface-rests) | function | ×1 | ×1 | No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task… | `packages/agent-factory/src/task/task-views.ts:432-434` |
| [`taskSpan`](#interface-taskSpan) | function | ×1 | ×1 | From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open. | `packages/agent-factory/src/task/task-views.ts:300-303` |

<a id="interface-sessionSummary"></a>

**`sessionSummary`** · `packages/agent-factory/src/task/task-views.ts:192-194` · function · ×7 files · ×7 uses

```ts
export async function sessionSummary(session: AgentSession): Promise<SessionSummary>
```

The summary of the session (none: empty), from `cachedSummary`.

<a id="interface-readScouts"></a>

**`readScouts`** · `packages/agent-factory/src/task/task-views.ts:270-284` · function · ×5 files · ×6 uses

```ts
export async function readScouts(caller: AgentCaller): Promise<ScoutRead[]>
```

The scouts started for `caller`, oldest first; their sessions from the caller's agent records.

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `packages/agent-factory/src/task/task-views.ts:46-75` · interface · ×3 files · ×5 uses

```ts
export interface SessionSummary
```

What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded.

<a id="interface-TaskLook"></a>

**`TaskLook`** · `packages/agent-factory/src/task/task-views.ts:312` · type · ×3 files · ×10 uses

```ts
export type TaskLook
```

What `taskLook` answers.

<a id="interface-refusal"></a>

**`refusal`** · `packages/agent-factory/src/task/task-views.ts:397-426` · function · ×3 files · ×3 uses

```ts
export function refusal(view: Omit<TaskView, "actions">, action: TaskActionName, wave: TaskWave): FactoryError | null
```

Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and
`TaskView.actions` lists. `wave`: what it reads of its wave. A task of a wave that no longer starts tasks takes
no more work but the answer to its question (invariant 2): from its review on, the gates and the reviewer have seen the
wave's central branch, and a commit of the task would reach it unseen (or, once merged, be lost). A done task its wave still
counts on (neither merged, cancelled nor removed) is not removed: removed, it would count as cancelled and strand the
tasks waiting for it; `waves.remove` removes it with its wave (`wave` null).

<a id="interface-taskLook"></a>

**`taskLook`** · `packages/agent-factory/src/task/task-views.ts:319-375` · function · ×3 files · ×6 uses

```ts
export async function taskLook(record: TaskRecord, wave: TaskWave): Promise<TaskLook>
```

The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing
while no runner starts it), its wall time by state and its scouts.
`wave`: what it reads of its wave (`TaskWave`).

<a id="interface-TaskWave"></a>

**`TaskWave`** · `packages/agent-factory/src/task/task-views.ts:43` · type · ×2 files · ×4 uses

```ts
export type TaskWave
```

What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed`
when its wave is gone. `isFinal`: the stage is one the wave rests in for good. `startsTasks`: the wave starts and runs
tasks at its stage.

<a id="interface-needsAttention"></a>

**`needsAttention`** · `packages/agent-factory/src/task/task-views.ts:437-439` · function · ×2 files · ×2 uses

```ts
export function needsAttention(view: TaskView): boolean
```

It rests and waits for someone: every resting state but `done`.

<a id="interface-scoutLastFacts"></a>

**`scoutLastFacts`** · `packages/agent-factory/src/task/task-views.ts:287-289` · function · ×2 files · ×2 uses

```ts
export function scoutLastFacts(scouts: readonly ScoutRead[]): [string, string][]
```

The end of each scout that ended, by agent handle.

<a id="interface-summarize"></a>

**`summarize`** · `packages/agent-factory/src/task/task-views.ts:91-145` · function · ×2 files · ×2 uses

```ts
export function summarize(entries: Record<string, unknown>[]): SessionSummary
```

The plugin's reducer (`rebuild`), and what it leaves out: usage, the coder's last message (its answer to the commit
message ask does not count) and its hand-overs. Prose is never searched for a hand-over.

<a id="interface-taskLastFacts"></a>

**`taskLastFacts`** · `packages/agent-factory/src/task/task-views.ts:292-295` · function · ×2 files · ×2 uses

```ts
export function taskLastFacts({ view, scouts }: TaskLook): Map<string, string>
```

The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends.

<a id="interface-taskTimeline"></a>

**`taskTimeline`** · `packages/agent-factory/src/task/task-views.ts:531-538` · function · ×2 files · ×3 uses

```ts
export async function taskTimeline(record: TaskRecord, since: number): Promise<{ entries: TimelineEntry[]; next: number }>
```

The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them.

<a id="interface-tasksIn"></a>

**`tasksIn`** · `packages/agent-factory/src/task/task-views.ts:561-566` · function · ×2 files · ×2 uses

```ts
export async function tasksIn(repo: string | undefined, tag: string | undefined): Promise<TaskRecord[]>
```

The tasks of `repo` (every repository's without), only those in the tag group `tag` when given.

<a id="interface-trackSummaryReads"></a>

**`trackSummaryReads`** · `packages/agent-factory/src/task/task-views.ts:185-189` · function · ×2 files · ×2 uses

```ts
export async function trackSummaryReads<T>(read: () => Promise<T>): Promise<{ value: T; isComplete: boolean }>
```

What `read` answers. `isComplete`: false when a session it summarized lacks its threads' messages, the engine being
unreachable and no summary of it stored.

<a id="interface-ScoutRead"></a>

**`ScoutRead`** · `packages/agent-factory/src/task/task-views.ts:267` · type · ×1 files · ×5 uses

```ts
export type ScoutRead
```

A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its session holds now and its first turn's usage.

<a id="interface-cachedSummary"></a>

**`cachedSummary`** · `packages/agent-factory/src/task/task-views.ts:231-264` · function · ×1 files · ×1 uses

```ts
export async function cachedSummary<Summary extends SessionSummary>(session: AgentSession, cacheSuffix: string, summarizeEntries: (entries: Record<string, unknown>[]) => Summary): Promise<Summary>
```

What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when the session
changed: its file, its threads or its activity marker; a thread session's also after a while (`isReusable`).
- On disk too, so that a new process does not read every session ever run: that of a finished task (`done`,
  `cancelled`), of a file at rest and of a thread session with a marker, in
  `cache/sessions/<file name, without one the session id><cacheSuffix>`, one suffix per `summarizeEntries`
- Never kept when the engine was unreachable: the threads' messages are missing in it
- `summarizeEntries`' result must survive JSON; a changed shape raises `SNAPSHOT_VERSION`

<a id="interface-currentTasks"></a>

**`currentTasks`** · `packages/agent-factory/src/task/task-views.ts:544-548` · function · ×1 files · ×1 uses

```ts
export async function currentTasks(records: readonly TaskRecord[], listedWaveIds: ReadonlySet<string>): Promise<TaskRecord[]>
```

Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within `RECENT_TASKS_MS`.

<a id="interface-lastActivity"></a>

**`lastActivity`** · `packages/agent-factory/src/task/task-views.ts:381-387` · function · ×1 files · ×1 uses

```ts
export async function lastActivity(session: AgentSession, threadActivityAt: string | null): Promise<number | null>
```

When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of
a session with engine threads, whose work is in their transcripts, `threadActivityAt` (its summary's).

<a id="interface-rests"></a>

**`rests`** · `packages/agent-factory/src/task/task-views.ts:432-434` · function · ×1 files · ×1 uses

```ts
export function rests(view: TaskView): boolean
```

No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task
waiting for the factory (`isFactoryTurn`: its wave's reviewer) does not rest.

<a id="interface-taskSpan"></a>

**`taskSpan`** · `packages/agent-factory/src/task/task-views.ts:300-303` · function · ×1 files · ×1 uses

```ts
export function taskSpan(view: TaskView): GraphSpan
```

From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open.
