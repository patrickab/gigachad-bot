# `packages/agent-factory/src/task/tasks.ts`

Stores the factory's list of tasks, one JSON record per task, and each task's lock.

The record says which repository, branch, session, wave and plan a task belongs to, so any process can find it. How the task is doing is not stored here: that comes from its session log.

Consumes:
- The factory's home directory

Provides:
- Reading, writing, listing and removing task records
- The lock that whoever checks a task's state and then starts a runner on it or removes it must hold; a message to a live runner goes to its inbox without it
- The rules for tags, which group tasks by path-like prefixes
- Reading only the records of known task ids, and finding a task by its id or unique prefix without parsing the others
- A task's start command from either stored form: the record's own field, else the file `<id>.start` beside it; with neither, or only empty ones, an error that names the task and the file

Invariants:
- A spawned runner holds the task's lock until it exits
- The id in a record must match its file name, and only UUID-shaped ids are read, so an id never holds a path separator

State:
- `<factoryHome>/tasks/` holds `<id>.json`, `<id>.log` for the runner's output and `<id>.lock`; an `<id>.start` there is read but not written or removed by this file

Facts:
- Listing skips invalid records silently, while reading one by id throws
- Removing a record here keeps the task's branch and its session file; the action that removes a task deletes the branch too
- A record without a role is a coder's
- The stored start command is sent again when a task that never reached a state is retried
- Finding a task by its session reads every record
- Listing reads every record not yet removed, so a caller that knows its ids asks for those alone

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/factory-agent.ts`](../pi/factory-agent.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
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
| [`TaskRecord`](#interface-TaskRecord) | interface | ×19 | ×73 |  | `packages/agent-factory/src/task/tasks.ts:15-51` |
| [`listTasks`](#interface-listTasks) | function | ×9 | ×13 | Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`. | `packages/agent-factory/src/task/tasks.ts:138-141` |
| [`readTask`](#interface-readTask) | function | ×9 | ×12 | The record in `&lt;id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid. | `packages/agent-factory/src/task/tasks.ts:105-115` |
| [`tasksWithIds`](#interface-tasksWithIds) | function | ×8 | ×8 | The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. | `packages/agent-factory/src/task/tasks.ts:144-146` |
| [`writeTask`](#interface-writeTask) | function | ×5 | ×9 |  | `packages/agent-factory/src/task/tasks.ts:100-102` |
| [`sessionTask`](#interface-sessionTask) | function | ×4 | ×8 | The record of the task whose Pi session is `sessionId`. | `packages/agent-factory/src/task/tasks.ts:156-158` |
| [`tagInGroup`](#interface-tagInGroup) | function | ×3 | ×3 | Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`. | `packages/agent-factory/src/task/tasks.ts:65-67` |
| [`ContractStamp`](#interface-ContractStamp) | type | ×2 | ×5 | A contract as a task saw it: the hash of the whole and of each fact (by its path in the store). | `packages/agent-factory/src/task/tasks.ts:54` |
| [`lockTask`](#interface-lockTask) | function | ×2 | ×3 | Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. | `packages/agent-factory/src/task/tasks.ts:168-170` |
| [`taskLockPath`](#interface-taskLockPath) | function | ×2 | ×5 |  | `packages/agent-factory/src/task/tasks.ts:96-98` |
| [`taskLogPath`](#interface-taskLogPath) | function | ×2 | ×4 | Where the detached runner of a task writes its stdout and stderr. | `packages/agent-factory/src/task/tasks.ts:92-94` |
| [`taskStart`](#interface-taskStart) | function | ×2 | ×2 | The task's `/factory start ...` command: the record's own `start`, else the content of `&lt;id>.start`; an empty one… | `packages/agent-factory/src/task/tasks.ts:118-123` |
| [`tasksDir`](#interface-tasksDir) | function | ×2 | ×3 |  | `packages/agent-factory/src/task/tasks.ts:79-81` |
| [`isTaskTag`](#interface-isTaskTag) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:60-62` |
| [`removeTask`](#interface-removeTask) | function | ×1 | ×2 | Removes the record, its runner log and its lock. The branch and session file stay. | `packages/agent-factory/src/task/tasks.ts:161-165` |
| [`systemUser`](#interface-systemUser) | function | ×1 | ×1 | The tag of a task started without one: the system user's name. | `packages/agent-factory/src/task/tasks.ts:70-77` |
| [`taskByIdOrPrefix`](#interface-taskByIdOrPrefix) | function | ×1 | ×1 | The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`. | `packages/agent-factory/src/task/tasks.ts:149-153` |

<a id="interface-TaskRecord"></a>

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:15-51` · interface · ×19 files · ×73 uses

```ts
export interface TaskRecord
```

<a id="interface-listTasks"></a>

**`listTasks`** · `packages/agent-factory/src/task/tasks.ts:138-141` · function · ×9 files · ×13 uses

```ts
export async function listTasks(repo?: string): Promise<TaskRecord[]>
```

Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`.

<a id="interface-readTask"></a>

**`readTask`** · `packages/agent-factory/src/task/tasks.ts:105-115` · function · ×9 files · ×12 uses

```ts
export async function readTask(id: string): Promise<TaskRecord>
```

The record in `<id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid.

<a id="interface-tasksWithIds"></a>

**`tasksWithIds`** · `packages/agent-factory/src/task/tasks.ts:144-146` · function · ×8 files · ×8 uses

```ts
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>>
```

The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out.

<a id="interface-writeTask"></a>

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:100-102` · function · ×5 files · ×9 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```

<a id="interface-sessionTask"></a>

**`sessionTask`** · `packages/agent-factory/src/task/tasks.ts:156-158` · function · ×4 files · ×8 uses

```ts
export async function sessionTask(sessionId: string): Promise<TaskRecord | undefined>
```

The record of the task whose Pi session is `sessionId`.

<a id="interface-tagInGroup"></a>

**`tagInGroup`** · `packages/agent-factory/src/task/tasks.ts:65-67` · function · ×3 files · ×3 uses

```ts
export function tagInGroup(tag: string, group: string): boolean
```

Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`.

<a id="interface-ContractStamp"></a>

**`ContractStamp`** · `packages/agent-factory/src/task/tasks.ts:54` · type · ×2 files · ×5 uses

```ts
export type ContractStamp
```

A contract as a task saw it: the hash of the whole and of each fact (by its path in the store).

<a id="interface-lockTask"></a>

**`lockTask`** · `packages/agent-factory/src/task/tasks.ts:168-170` · function · ×2 files · ×3 uses

```ts
export async function lockTask(id: string): Promise<void>
```

Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it.

<a id="interface-taskLockPath"></a>

**`taskLockPath`** · `packages/agent-factory/src/task/tasks.ts:96-98` · function · ×2 files · ×5 uses

```ts
export function taskLockPath(id: string): string
```

<a id="interface-taskLogPath"></a>

**`taskLogPath`** · `packages/agent-factory/src/task/tasks.ts:92-94` · function · ×2 files · ×4 uses

```ts
export function taskLogPath(id: string): string
```

Where the detached runner of a task writes its stdout and stderr.

<a id="interface-taskStart"></a>

**`taskStart`** · `packages/agent-factory/src/task/tasks.ts:118-123` · function · ×2 files · ×2 uses

```ts
export async function taskStart(record: Pick<TaskRecord, "id"> & Partial<Pick<TaskRecord, "start">>): Promise<string>
```

The task's `/factory start ...` command: the record's own `start`, else the content of `<id>.start`; an empty one counts as missing.

<a id="interface-tasksDir"></a>

**`tasksDir`** · `packages/agent-factory/src/task/tasks.ts:79-81` · function · ×2 files · ×3 uses

```ts
export function tasksDir(): string
```

<a id="interface-isTaskTag"></a>

**`isTaskTag`** · `packages/agent-factory/src/task/tasks.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function isTaskTag(tag: string): boolean
```

<a id="interface-removeTask"></a>

**`removeTask`** · `packages/agent-factory/src/task/tasks.ts:161-165` · function · ×1 files · ×2 uses

```ts
export async function removeTask(id: string): Promise<void>
```

Removes the record, its runner log and its lock. The branch and session file stay.

<a id="interface-systemUser"></a>

**`systemUser`** · `packages/agent-factory/src/task/tasks.ts:70-77` · function · ×1 files · ×1 uses

```ts
export function systemUser(): string
```

The tag of a task started without one: the system user's name.

<a id="interface-taskByIdOrPrefix"></a>

**`taskByIdOrPrefix`** · `packages/agent-factory/src/task/tasks.ts:149-153` · function · ×1 files · ×1 uses

```ts
export async function taskByIdOrPrefix(id: string): Promise<TaskRecord>
```

The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`.
