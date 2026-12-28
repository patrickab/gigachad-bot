# `genai-host/src/tools/schedule.ts`

The agent tools that create, list and delete the user's scheduled tasks, which the backend keeps and runs.

Consumes:
- The backend's scheduled-task routes of the thread

Provides:
- `schedule_task` (create or change), `list_scheduled_tasks` and `delete_scheduled_task`

Invariants:
- src/lib/threads/task_scheduler.py runs the tasks, so they come due whether or not a session is open

Facts:
- The user manages the same tasks in the app
- A preview's scheduler starts no task by itself

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scheduleTools`](#interface-scheduleTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/schedule.ts:41-123` |
| [`ScheduledTask`](#interface-ScheduledTask) | type | ×0 | ×0 |  | `genai-host/src/tools/schedule.ts:16-26` |

<a id="interface-scheduleTools"></a>

**`scheduleTools`** · `genai-host/src/tools/schedule.ts:41-123` · constant · ×1 files · ×1 uses

```ts
export const scheduleTools: ToolFactory
```

<a id="interface-ScheduledTask"></a>

**`ScheduledTask`** · `genai-host/src/tools/schedule.ts:16-26` · type · ×0 files · ×0 uses

```ts
export type ScheduledTask
```
