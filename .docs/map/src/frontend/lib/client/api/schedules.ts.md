# `src/frontend/lib/client/api/schedules.ts`

Backend calls to manage the user's scheduled tasks, which run an agent at set times.

Consumes:
- Backend routes under `/api/scheduled-tasks`
- The task and run types of the schedules domain module

Provides:
- Listing, creating, replacing, enabling, running at once and deleting scheduled tasks
- A task's last runs, newest first

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/schedules.ts`](../../domain/schedules.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createScheduledTask`](#interface-createScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:11-13` |
| [`deleteScheduledTask`](#interface-deleteScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:27-29` |
| [`enableScheduledTask`](#interface-enableScheduledTask) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/schedules.ts:19-21` |
| [`fetchScheduledTasks`](#interface-fetchScheduledTasks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:7-9` |
| [`fetchTaskRuns`](#interface-fetchTaskRuns) | function | ×1 | ×1 | The task's last runs, newest first. | `src/frontend/lib/client/api/schedules.ts:32-34` |
| [`replaceScheduledTask`](#interface-replaceScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:15-17` |
| [`runScheduledTask`](#interface-runScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:23-25` |

<a id="interface-createScheduledTask"></a>

**`createScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function createScheduledTask(task: TaskDefinition): Promise<ScheduledTask>
```

<a id="interface-deleteScheduledTask"></a>

**`deleteScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteScheduledTask(taskId: string): Promise<void>
```

<a id="interface-enableScheduledTask"></a>

**`enableScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function enableScheduledTask(taskId: string, enabled: boolean): Promise<ScheduledTask>
```

<a id="interface-fetchScheduledTasks"></a>

**`fetchScheduledTasks`** · `src/frontend/lib/client/api/schedules.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchScheduledTasks(signal?: AbortSignal): Promise<ScheduledTask[]>
```

<a id="interface-fetchTaskRuns"></a>

**`fetchTaskRuns`** · `src/frontend/lib/client/api/schedules.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function fetchTaskRuns(taskId: string, signal?: AbortSignal): Promise<TaskRun[]>
```

The task's last runs, newest first.

<a id="interface-replaceScheduledTask"></a>

**`replaceScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function replaceScheduledTask(taskId: string, task: TaskDefinition): Promise<ScheduledTask>
```

<a id="interface-runScheduledTask"></a>

**`runScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function runScheduledTask(taskId: string): Promise<ScheduledTask>
```
