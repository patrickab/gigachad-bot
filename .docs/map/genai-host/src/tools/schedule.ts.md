# `genai-host/src/tools/schedule.ts`

The `schedule_task`, `list_scheduled_tasks` and `delete_scheduled_task` tools of gigachad's MCP tool server: an agent…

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
| [`scheduleTools`](#interface-scheduleTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/schedule.ts:47-129` |
| [`ScheduledTask`](#interface-ScheduledTask) | type | ×0 | ×0 | A scheduled task as the backend answers it, as far as the tools read it. | `genai-host/src/tools/schedule.ts:21-31` |

<a id="interface-scheduleTools"></a>

**`scheduleTools`** · `genai-host/src/tools/schedule.ts:47-129` · constant · ×1 files · ×1 uses

```ts
export const scheduleTools: ToolFactory
```

<a id="interface-ScheduledTask"></a>

**`ScheduledTask`** · `genai-host/src/tools/schedule.ts:21-31` · type · ×0 files · ×0 uses

```ts
export type ScheduledTask
```

A scheduled task as the backend answers it, as far as the tools read it.
