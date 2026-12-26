# `packages/agent-factory/src/task/tasks.ts`

Stores the factory's list of tasks, one JSON record per task, and each task's start command and lock.

The record says which repository, branch, session, wave and plan a task belongs to, so any process can find it. How the task is doing is not stored here: that comes from its session log.

Consumes:
- The factory's home directory

Provides:
- Reading, writing, listing and removing task records
- The lock that whoever checks a task's state and then starts a runner on it or removes it must hold; a message to a live runner goes to its inbox without it
- The rules for tags, which group tasks by path-like prefixes
- Reading only the records of known task ids, and finding a task by its id or unique prefix without parsing the others
- Choosing tasks by origin, wave or repository from an index, without reading the records already in it
- A task's start command from either stored form: an older record's own field, else the file `<id>.start`; with neither, or only empty ones, an error that names the task and the file
- A signal that a task's log holds news: whoever records it rewrites the empty marker `<id>.changed`, so a watcher of the directory needs no session file

Invariants:
- A new task's start file is written before its record, so no record exists without its start command
- A spawned runner holds the task's lock until it exits
- The id in a record must match its file name, and only UUID-shaped ids are read, so an id never holds a path separator
- The signal is given only after the entry can be read in the log; a failed one is logged and never fails the recording
- A record's origin, wave and repository must not change after its first write: the index never reads them again

State:
- `<factoryHome>/tasks/` holds `<id>.json`, `<id>.start` with the start command, `<id>.log` for the runner's output, `<id>.lock` and the marker `<id>.changed`
- `<factoryHome>/tasks/index/records.jsonl` caches id, origin, wave and repository of each record

Facts:
- The index is appended without a lock: a task twice in it does no harm, a missing or cut line is filled again from the record, and a line of a removed task stays but is not answered
- An invalid record never enters the index, so each index read tries it again
- The start command lies outside the record because listings parse every record; the inline field stays readable because records a migration skipped keep it
- Listing skips invalid records silently, while reading one by id throws
- Removing a record here keeps the task's branch and its session file; the action that removes a task deletes the branch too
- A record without a role is a coder's
- The stored start command is sent again when a task that never reached a state is retried
- Finding a task by its session reads every record: it serves a user's own Pi, which knows no task id
- Listing reads every record not yet removed, so a caller that knows its ids asks for those alone

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/scripts/migrate-task-starts.ts`](../../scripts/migrate-task-starts.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](../wave/wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskRecord`](#interface-TaskRecord) | interface | ×25 | ×86 |  | `packages/agent-factory/src/task/tasks.ts:22-55` |
| [`readTask`](#interface-readTask) | function | ×11 | ×18 | The record in `&lt;id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid. | `packages/agent-factory/src/task/tasks.ts:133-143` |
| [`tasksWithIds`](#interface-tasksWithIds) | function | ×10 | ×10 | The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. | `packages/agent-factory/src/task/tasks.ts:177-179` |
| [`listTasks`](#interface-listTasks) | function | ×9 | ×11 | Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`,… | `packages/agent-factory/src/task/tasks.ts:171-174` |
| [`writeTask`](#interface-writeTask) | function | ×6 | ×10 |  | `packages/agent-factory/src/task/tasks.ts:128-130` |
| [`tagInGroup`](#interface-tagInGroup) | function | ×4 | ×4 | Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`. | `packages/agent-factory/src/task/tasks.ts:72-74` |
| [`lockTask`](#interface-lockTask) | function | ×3 | ×4 | Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. | `packages/agent-factory/src/task/tasks.ts:219-221` |
| [`taskLockPath`](#interface-taskLockPath) | function | ×3 | ×6 |  | `packages/agent-factory/src/task/tasks.ts:107-109` |
| [`tasksDir`](#interface-tasksDir) | function | ×3 | ×5 |  | `packages/agent-factory/src/task/tasks.ts:86-88` |
| [`ContractStamp`](#interface-ContractStamp) | type | ×2 | ×5 | A contract as a task saw it: the hash of the whole and of each fact (by its path in the store). | `packages/agent-factory/src/task/tasks.ts:58` |
| [`signalTaskChanged`](#interface-signalTaskChanged) | function | ×2 | ×2 | Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log. Never… | `packages/agent-factory/src/task/tasks.ts:120-126` |
| [`taskLogPath`](#interface-taskLogPath) | function | ×2 | ×4 | Where the detached runner of a task writes its stdout and stderr. | `packages/agent-factory/src/task/tasks.ts:103-105` |
| [`writeTaskStart`](#interface-writeTaskStart) | function | ×2 | ×2 | Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without… | `packages/agent-factory/src/task/tasks.ts:146-148` |
| [`IndexedTask`](#interface-IndexedTask) | type | ×1 | ×7 | A line of the task index: the fields of a record that never change after its first write. | `packages/agent-factory/src/task/tasks.ts:61` |
| [`indexedTasks`](#interface-indexedTasks) | function | ×1 | ×2 | Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is… | `packages/agent-factory/src/task/tasks.ts:182-190` |
| [`isTaskTag`](#interface-isTaskTag) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:67-69` |
| [`removeTask`](#interface-removeTask) | function | ×1 | ×2 | Removes the record, its start command, its runner log, its lock and its marker. The branch and session file stay. | `packages/agent-factory/src/task/tasks.ts:210-216` |
| [`sessionTask`](#interface-sessionTask) | function | ×1 | ×1 | The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task… | `packages/agent-factory/src/task/tasks.ts:205-207` |
| [`systemUser`](#interface-systemUser) | function | ×1 | ×1 | The tag of a task started without one: the system user's name. | `packages/agent-factory/src/task/tasks.ts:77-84` |
| [`taskByIdOrPrefix`](#interface-taskByIdOrPrefix) | function | ×1 | ×1 | The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`. | `packages/agent-factory/src/task/tasks.ts:198-202` |
| [`taskChangedPath`](#interface-taskChangedPath) | function | ×1 | ×1 | Rewritten empty after every entry of the task's log that tells its news (`signalTaskChanged`). | `packages/agent-factory/src/task/tasks.ts:112-114` |
| [`taskStart`](#interface-taskStart) | function | ×1 | ×1 | The task's `/factory start ...` command, sent again by a retry of a task without a state: the record's own `start`,… | `packages/agent-factory/src/task/tasks.ts:151-156` |

<a id="interface-TaskRecord"></a>

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:22-55` · interface · ×25 files · ×86 uses

```ts
export interface TaskRecord
```

<a id="interface-readTask"></a>

**`readTask`** · `packages/agent-factory/src/task/tasks.ts:133-143` · function · ×11 files · ×18 uses

```ts
export async function readTask(id: string): Promise<TaskRecord>
```

The record in `<id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid.

<a id="interface-tasksWithIds"></a>

**`tasksWithIds`** · `packages/agent-factory/src/task/tasks.ts:177-179` · function · ×10 files · ×10 uses

```ts
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>>
```

The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out.

<a id="interface-listTasks"></a>

**`listTasks`** · `packages/agent-factory/src/task/tasks.ts:171-174` · function · ×9 files · ×11 uses

```ts
export async function listTasks(repo?: string): Promise<TaskRecord[]>
```

Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`, to choose them by origin, wave or repo `indexedTasks`.

<a id="interface-writeTask"></a>

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:128-130` · function · ×6 files · ×10 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```

<a id="interface-tagInGroup"></a>

**`tagInGroup`** · `packages/agent-factory/src/task/tasks.ts:72-74` · function · ×4 files · ×4 uses

```ts
export function tagInGroup(tag: string, group: string): boolean
```

Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`.

<a id="interface-lockTask"></a>

**`lockTask`** · `packages/agent-factory/src/task/tasks.ts:219-221` · function · ×3 files · ×4 uses

```ts
export async function lockTask(id: string): Promise<void>
```

Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it.

<a id="interface-taskLockPath"></a>

**`taskLockPath`** · `packages/agent-factory/src/task/tasks.ts:107-109` · function · ×3 files · ×6 uses

```ts
export function taskLockPath(id: string): string
```

<a id="interface-tasksDir"></a>

**`tasksDir`** · `packages/agent-factory/src/task/tasks.ts:86-88` · function · ×3 files · ×5 uses

```ts
export function tasksDir(): string
```

<a id="interface-ContractStamp"></a>

**`ContractStamp`** · `packages/agent-factory/src/task/tasks.ts:58` · type · ×2 files · ×5 uses

```ts
export type ContractStamp
```

A contract as a task saw it: the hash of the whole and of each fact (by its path in the store).

<a id="interface-signalTaskChanged"></a>

**`signalTaskChanged`** · `packages/agent-factory/src/task/tasks.ts:120-126` · function · ×2 files · ×2 uses

```ts
export function signalTaskChanged(id: string): void
```

Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log.
Never throws: the entry is recorded, a failed signal is only logged.

<a id="interface-taskLogPath"></a>

**`taskLogPath`** · `packages/agent-factory/src/task/tasks.ts:103-105` · function · ×2 files · ×4 uses

```ts
export function taskLogPath(id: string): string
```

Where the detached runner of a task writes its stdout and stderr.

<a id="interface-writeTaskStart"></a>

**`writeTaskStart`** · `packages/agent-factory/src/task/tasks.ts:146-148` · function · ×2 files · ×2 uses

```ts
export async function writeTaskStart(id: string, command: string): Promise<void>
```

Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without one.

<a id="interface-IndexedTask"></a>

**`IndexedTask`** · `packages/agent-factory/src/task/tasks.ts:61` · type · ×1 files · ×7 uses

```ts
export type IndexedTask
```

A line of the task index: the fields of a record that never change after its first write.

<a id="interface-indexedTasks"></a>

**`indexedTasks`** · `packages/agent-factory/src/task/tasks.ts:182-190` · function · ×1 files · ×2 uses

```ts
export async function indexedTasks(): Promise<IndexedTask[]>
```

Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is left out.

<a id="interface-isTaskTag"></a>

**`isTaskTag`** · `packages/agent-factory/src/task/tasks.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function isTaskTag(tag: string): boolean
```

<a id="interface-removeTask"></a>

**`removeTask`** · `packages/agent-factory/src/task/tasks.ts:210-216` · function · ×1 files · ×2 uses

```ts
export async function removeTask(id: string): Promise<void>
```

Removes the record, its start command, its runner log, its lock and its marker. The branch and session file stay.

<a id="interface-sessionTask"></a>

**`sessionTask`** · `packages/agent-factory/src/task/tasks.ts:205-207` · function · ×1 files · ×1 uses

```ts
export async function sessionTask(sessionId: string): Promise<TaskRecord | undefined>
```

The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task id; else `readTask`.

<a id="interface-systemUser"></a>

**`systemUser`** · `packages/agent-factory/src/task/tasks.ts:77-84` · function · ×1 files · ×1 uses

```ts
export function systemUser(): string
```

The tag of a task started without one: the system user's name.

<a id="interface-taskByIdOrPrefix"></a>

**`taskByIdOrPrefix`** · `packages/agent-factory/src/task/tasks.ts:198-202` · function · ×1 files · ×1 uses

```ts
export async function taskByIdOrPrefix(id: string): Promise<TaskRecord>
```

The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`.

<a id="interface-taskChangedPath"></a>

**`taskChangedPath`** · `packages/agent-factory/src/task/tasks.ts:112-114` · function · ×1 files · ×1 uses

```ts
export function taskChangedPath(id: string): string
```

Rewritten empty after every entry of the task's log that tells its news (`signalTaskChanged`).

<a id="interface-taskStart"></a>

**`taskStart`** · `packages/agent-factory/src/task/tasks.ts:151-156` · function · ×1 files · ×1 uses

```ts
export async function taskStart(record: Pick<TaskRecord, "id" | "start">): Promise<string>
```

The task's `/factory start ...` command, sent again by a retry of a task without a state: the record's own `start`, else the content of `<id>.start`; an empty one counts as missing.
