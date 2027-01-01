# `packages/agent-factory/src/task/tasks.ts`

Stores the factory's list of tasks, one JSON record per task, and each task's start command, lock and markers.

The record says which repository, branch, session, wave and plan a task belongs to, so any process can find it. How the task is doing is not stored here: that comes from its session log.

Consumes:
- The factory's home directory

Provides:
- Reading, writing, listing and removing task records
- The lock that whoever checks a task's state and then starts a runner on it or removes it must hold; a message to a live runner goes to its inbox without it
- The rules for tags, which group tasks by path-like prefixes
- Reading only the records of known task ids, and finding a task by its id or unique prefix without parsing the others
- Choosing tasks by origin, wave, repository or tag from an index, without reading the records it already holds in full
- A task's start command from the file `<id>.start`; a missing or empty one is an error that names the task and the file
- A signal that a task's log holds news: whoever records it rewrites the empty marker `<id>.changed`, so a watcher of the directory needs no session file
- Telling a task that is not stored (null) from one whose record cannot be read (an error), for a caller that acts on the difference
- The task's lock for a user's Pi that works the task itself, and whether such a Pi holds it
- The task's lock for the process that launches a task, and whether that launch is still under way
- A lasting mark that a cancel was asked for and is not yet recorded, which outlives the caller that asked

Invariants:
- A new task's start file is written before its record, so no record exists without its start command
- A spawned runner holds the task's lock until it exits
- The id in a record must match its file name, and only UUID-shaped ids are read, so an id never holds a path separator
- The signal is given only after the entry can be read in the log; a failed one is logged and never fails the recording
- A record's origin, wave, repository and tag must not change after its first write: the index never reads them again
- The mark of a Pi is written before it takes the lock and counts only while the process it names, by pid and start time, holds the lock: a runner that takes over a crashed Pi's lock is a runner
- The launch mark is taken with the lock before the task's first record write and removed once the runner has the lock; it too counts only while the named process holds the lock, so a launch whose process died is none

State:
- `<factoryHome>/tasks/` holds `<id>.json`, `<id>.start` with the start command, `<id>.log` for the runner's output, `<id>.lock`, the marks `<id>.pi` and `<id>.launch`, the marker `<id>.changed` and the cancel request `<id>.cancel`
- `<factoryHome>/tasks/index/records.jsonl` caches id, origin, wave, repository and tag of each record

Facts:
- The index is appended without a lock: a task twice in it does no harm, a missing or cut line is filled again from the record, and a line of a removed task stays but is not answered
- An index line without a tag counts as missing and the last line with one holds: older releases running beside this one go on adding such lines
- An invalid record never enters the index, so each index read tries it again
- The start command lies outside the record because listings parse every record
- Listing and the lookup of known ids skip a missing or invalid record silently, while reading a single one by id throws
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

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](coder-inbox.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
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
| [`TaskRecord`](#interface-TaskRecord) | interface | ×30 | ×115 |  | `packages/agent-factory/src/task/tasks.ts:28-59` |
| [`tasksWithIds`](#interface-tasksWithIds) | function | ×14 | ×16 | The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. | `packages/agent-factory/src/task/tasks.ts:219-221` |
| [`readTask`](#interface-readTask) | function | ×12 | ×18 | The record in `&lt;id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid. | `packages/agent-factory/src/task/tasks.ts:164-174` |
| [`listTasks`](#interface-listTasks) | function | ×7 | ×9 | Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`,… | `packages/agent-factory/src/task/tasks.ts:213-216` |
| [`writeTask`](#interface-writeTask) | function | ×6 | ×11 |  | `packages/agent-factory/src/task/tasks.ts:159-161` |
| [`readStoredTask`](#interface-readStoredTask) | function | ×5 | ×8 | The task's record; null only when none is stored. Any other failure throws as `readTask`. | `packages/agent-factory/src/task/tasks.ts:177-185` |
| [`taskLockPath`](#interface-taskLockPath) | function | ×5 | ×10 |  | `packages/agent-factory/src/task/tasks.ts:111-113` |
| [`indexedTasks`](#interface-indexedTasks) | function | ×4 | ×5 | Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is… | `packages/agent-factory/src/task/tasks.ts:224-234` |
| [`tagInGroup`](#interface-tagInGroup) | function | ×4 | ×4 | Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`. | `packages/agent-factory/src/task/tasks.ts:76-78` |
| [`tasksDir`](#interface-tasksDir) | function | ×4 | ×6 |  | `packages/agent-factory/src/task/tasks.ts:90-92` |
| [`isCancelRequested`](#interface-isCancelRequested) | function | ×3 | ×5 |  | `packages/agent-factory/src/task/tasks.ts:151-153` |
| [`isHeldByPi`](#interface-isHeldByPi) | function | ×3 | ×4 | Whether a user's Pi session holds the task's lock (`lockTaskInPi`): it works the task, and there is no runner. The mark… | `packages/agent-factory/src/task/tasks.ts:304-306` |
| [`lockTask`](#interface-lockTask) | function | ×3 | ×4 | Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. | `packages/agent-factory/src/task/tasks.ts:271-273` |
| [`signalTaskChanged`](#interface-signalTaskChanged) | function | ×3 | ×5 | Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log. Never… | `packages/agent-factory/src/task/tasks.ts:134-140` |
| [`ContractStamp`](#interface-ContractStamp) | type | ×2 | ×5 | A contract as a task saw it: the hash of the whole and of each fact (by its path in the store). | `packages/agent-factory/src/task/tasks.ts:62` |
| [`sessionTask`](#interface-sessionTask) | function | ×2 | ×2 | The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task… | `packages/agent-factory/src/task/tasks.ts:254-256` |
| [`taskChangedPath`](#interface-taskChangedPath) | function | ×2 | ×3 | Rewritten empty after every entry of the task's log that tells its news (`signalTaskChanged`). | `packages/agent-factory/src/task/tasks.ts:126-128` |
| [`taskLogPath`](#interface-taskLogPath) | function | ×2 | ×4 | Where the detached runner of a task writes its stdout and stderr. | `packages/agent-factory/src/task/tasks.ts:107-109` |
| [`taskStart`](#interface-taskStart) | function | ×2 | ×2 | The task's `/factory start ...` command from `&lt;id>.start`, sent again by a retry of a task without a state; an empty… | `packages/agent-factory/src/task/tasks.ts:193-198` |
| [`writeTaskStart`](#interface-writeTaskStart) | function | ×2 | ×2 | Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without… | `packages/agent-factory/src/task/tasks.ts:188-190` |
| [`IndexedTask`](#interface-IndexedTask) | type | ×1 | ×7 | A line of the task index: the fields of a record that never change after its first write. | `packages/agent-factory/src/task/tasks.ts:65` |
| [`endCancelRequest`](#interface-endCancelRequest) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/tasks.ts:155-157` |
| [`endTaskLaunch`](#interface-endTaskLaunch) | function | ×1 | ×1 | Removes the launch's mark: a later action of this process under the task's lock is no launch. | `packages/agent-factory/src/task/tasks.ts:292-294` |
| [`isBeingLaunched`](#interface-isBeingLaunched) | function | ×1 | ×1 | Whether the process that launches the task (`lockTaskForLaunch`) still holds its lock: no runner has it yet. False once… | `packages/agent-factory/src/task/tasks.ts:309-311` |
| [`isTaskTag`](#interface-isTaskTag) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:71-73` |
| [`lockTaskForLaunch`](#interface-lockTaskForLaunch) | function | ×1 | ×1 | `lockTask` for the process that launches the task: call it before the task's first `writeTask`, and `endTaskLaunch`… | `packages/agent-factory/src/task/tasks.ts:286-289` |
| [`lockTaskInPi`](#interface-lockTaskInPi) | function | ×1 | ×1 | `lockTask` for a user's Pi session that works the task itself. Its process may name the session in its arguments, as a… | `packages/agent-factory/src/task/tasks.ts:279-283` |
| [`removeTask`](#interface-removeTask) | function | ×1 | ×2 | Removes the record, its start command, its runner log, its lock and its markers. The branch and session file stay. | `packages/agent-factory/src/task/tasks.ts:259-268` |
| [`requestCancel`](#interface-requestCancel) | function | ×1 | ×1 | Records that the task is to be cancelled, until `endCancelRequest`. | `packages/agent-factory/src/task/tasks.ts:147-149` |
| [`systemUser`](#interface-systemUser) | function | ×1 | ×1 | The tag of a task started without one: the system user's name. | `packages/agent-factory/src/task/tasks.ts:81-88` |
| [`taskByIdOrPrefix`](#interface-taskByIdOrPrefix) | function | ×1 | ×1 | The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`. | `packages/agent-factory/src/task/tasks.ts:242-245` |
| [`tasksStartingWith`](#interface-tasksStartingWith) | function | ×1 | ×1 | The records of the tasks whose id is `prefix` or starts with it, oldest first; a full id reads its record alone. | `packages/agent-factory/src/task/tasks.ts:248-251` |

<a id="interface-TaskRecord"></a>

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:28-59` · interface · ×30 files · ×115 uses

```ts
export interface TaskRecord
```

<a id="interface-tasksWithIds"></a>

**`tasksWithIds`** · `packages/agent-factory/src/task/tasks.ts:219-221` · function · ×14 files · ×16 uses

```ts
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>>
```

The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out.

<a id="interface-readTask"></a>

**`readTask`** · `packages/agent-factory/src/task/tasks.ts:164-174` · function · ×12 files · ×18 uses

```ts
export async function readTask(id: string): Promise<TaskRecord>
```

The record in `<id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid.

<a id="interface-listTasks"></a>

**`listTasks`** · `packages/agent-factory/src/task/tasks.ts:213-216` · function · ×7 files · ×9 uses

```ts
export async function listTasks(repo?: string): Promise<TaskRecord[]>
```

Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`, to choose them by origin, wave, repo or tag `indexedTasks`.

<a id="interface-writeTask"></a>

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:159-161` · function · ×6 files · ×11 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```

<a id="interface-readStoredTask"></a>

**`readStoredTask`** · `packages/agent-factory/src/task/tasks.ts:177-185` · function · ×5 files · ×8 uses

```ts
export async function readStoredTask(id: string): Promise<TaskRecord | null>
```

The task's record; null only when none is stored. Any other failure throws as `readTask`.

<a id="interface-taskLockPath"></a>

**`taskLockPath`** · `packages/agent-factory/src/task/tasks.ts:111-113` · function · ×5 files · ×10 uses

```ts
export function taskLockPath(id: string): string
```

<a id="interface-indexedTasks"></a>

**`indexedTasks`** · `packages/agent-factory/src/task/tasks.ts:224-234` · function · ×4 files · ×5 uses

```ts
export async function indexedTasks(): Promise<IndexedTask[]>
```

Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is left out.

<a id="interface-tagInGroup"></a>

**`tagInGroup`** · `packages/agent-factory/src/task/tasks.ts:76-78` · function · ×4 files · ×4 uses

```ts
export function tagInGroup(tag: string, group: string): boolean
```

Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`.

<a id="interface-tasksDir"></a>

**`tasksDir`** · `packages/agent-factory/src/task/tasks.ts:90-92` · function · ×4 files · ×6 uses

```ts
export function tasksDir(): string
```

<a id="interface-isCancelRequested"></a>

**`isCancelRequested`** · `packages/agent-factory/src/task/tasks.ts:151-153` · function · ×3 files · ×5 uses

```ts
export function isCancelRequested(id: string): boolean
```

<a id="interface-isHeldByPi"></a>

**`isHeldByPi`** · `packages/agent-factory/src/task/tasks.ts:304-306` · function · ×3 files · ×4 uses

```ts
export async function isHeldByPi(id: string): Promise<boolean>
```

Whether a user's Pi session holds the task's lock (`lockTaskInPi`): it works the task, and there is no runner. The mark
a crashed Pi left is of a process that does not hold the lock.

<a id="interface-lockTask"></a>

**`lockTask`** · `packages/agent-factory/src/task/tasks.ts:271-273` · function · ×3 files · ×4 uses

```ts
export async function lockTask(id: string): Promise<void>
```

Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it.

<a id="interface-signalTaskChanged"></a>

**`signalTaskChanged`** · `packages/agent-factory/src/task/tasks.ts:134-140` · function · ×3 files · ×5 uses

```ts
export function signalTaskChanged(id: string): void
```

Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log.
Never throws: the entry is recorded, a failed signal is only logged.

<a id="interface-ContractStamp"></a>

**`ContractStamp`** · `packages/agent-factory/src/task/tasks.ts:62` · type · ×2 files · ×5 uses

```ts
export type ContractStamp
```

A contract as a task saw it: the hash of the whole and of each fact (by its path in the store).

<a id="interface-sessionTask"></a>

**`sessionTask`** · `packages/agent-factory/src/task/tasks.ts:254-256` · function · ×2 files · ×2 uses

```ts
export async function sessionTask(sessionId: string): Promise<TaskRecord | undefined>
```

The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task id; else `readTask`.

<a id="interface-taskChangedPath"></a>

**`taskChangedPath`** · `packages/agent-factory/src/task/tasks.ts:126-128` · function · ×2 files · ×3 uses

```ts
export function taskChangedPath(id: string): string
```

Rewritten empty after every entry of the task's log that tells its news (`signalTaskChanged`).

<a id="interface-taskLogPath"></a>

**`taskLogPath`** · `packages/agent-factory/src/task/tasks.ts:107-109` · function · ×2 files · ×4 uses

```ts
export function taskLogPath(id: string): string
```

Where the detached runner of a task writes its stdout and stderr.

<a id="interface-taskStart"></a>

**`taskStart`** · `packages/agent-factory/src/task/tasks.ts:193-198` · function · ×2 files · ×2 uses

```ts
export async function taskStart(record: Pick<TaskRecord, "id">): Promise<string>
```

The task's `/factory start ...` command from `<id>.start`, sent again by a retry of a task without a state; an empty one counts as missing.

<a id="interface-writeTaskStart"></a>

**`writeTaskStart`** · `packages/agent-factory/src/task/tasks.ts:188-190` · function · ×2 files · ×2 uses

```ts
export async function writeTaskStart(id: string, command: string): Promise<void>
```

Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without one.

<a id="interface-IndexedTask"></a>

**`IndexedTask`** · `packages/agent-factory/src/task/tasks.ts:65` · type · ×1 files · ×7 uses

```ts
export type IndexedTask
```

A line of the task index: the fields of a record that never change after its first write.

<a id="interface-endCancelRequest"></a>

**`endCancelRequest`** · `packages/agent-factory/src/task/tasks.ts:155-157` · function · ×1 files · ×2 uses

```ts
export async function endCancelRequest(id: string): Promise<void>
```

<a id="interface-endTaskLaunch"></a>

**`endTaskLaunch`** · `packages/agent-factory/src/task/tasks.ts:292-294` · function · ×1 files · ×1 uses

```ts
export async function endTaskLaunch(id: string): Promise<void>
```

Removes the launch's mark: a later action of this process under the task's lock is no launch.

<a id="interface-isBeingLaunched"></a>

**`isBeingLaunched`** · `packages/agent-factory/src/task/tasks.ts:309-311` · function · ×1 files · ×1 uses

```ts
export async function isBeingLaunched(id: string): Promise<boolean>
```

Whether the process that launches the task (`lockTaskForLaunch`) still holds its lock: no runner has it yet. False once that process died.

<a id="interface-isTaskTag"></a>

**`isTaskTag`** · `packages/agent-factory/src/task/tasks.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function isTaskTag(tag: string): boolean
```

<a id="interface-lockTaskForLaunch"></a>

**`lockTaskForLaunch`** · `packages/agent-factory/src/task/tasks.ts:286-289` · function · ×1 files · ×1 uses

```ts
export async function lockTaskForLaunch(id: string): Promise<void>
```

`lockTask` for the process that launches the task: call it before the task's first `writeTask`, and `endTaskLaunch` once its runner has the lock.

<a id="interface-lockTaskInPi"></a>

**`lockTaskInPi`** · `packages/agent-factory/src/task/tasks.ts:279-283` · function · ×1 files · ×1 uses

```ts
export async function lockTaskInPi(id: string): Promise<void>
```

`lockTask` for a user's Pi session that works the task itself. Its process may name the session in its arguments, as
a runner does, so it says who it is before it holds the lock.

<a id="interface-removeTask"></a>

**`removeTask`** · `packages/agent-factory/src/task/tasks.ts:259-268` · function · ×1 files · ×2 uses

```ts
export async function removeTask(id: string): Promise<void>
```

Removes the record, its start command, its runner log, its lock and its markers. The branch and session file stay.

<a id="interface-requestCancel"></a>

**`requestCancel`** · `packages/agent-factory/src/task/tasks.ts:147-149` · function · ×1 files · ×1 uses

```ts
export async function requestCancel(id: string): Promise<void>
```

Records that the task is to be cancelled, until `endCancelRequest`.

<a id="interface-systemUser"></a>

**`systemUser`** · `packages/agent-factory/src/task/tasks.ts:81-88` · function · ×1 files · ×1 uses

```ts
export function systemUser(): string
```

The tag of a task started without one: the system user's name.

<a id="interface-taskByIdOrPrefix"></a>

**`taskByIdOrPrefix`** · `packages/agent-factory/src/task/tasks.ts:242-245` · function · ×1 files · ×1 uses

```ts
export async function taskByIdOrPrefix(id: string): Promise<TaskRecord>
```

The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`.

<a id="interface-tasksStartingWith"></a>

**`tasksStartingWith`** · `packages/agent-factory/src/task/tasks.ts:248-251` · function · ×1 files · ×1 uses

```ts
export async function tasksStartingWith(prefix: string): Promise<TaskRecord[]>
```

The records of the tasks whose id is `prefix` or starts with it, oldest first; a full id reads its record alone.
