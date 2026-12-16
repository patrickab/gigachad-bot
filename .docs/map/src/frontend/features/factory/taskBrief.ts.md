# `src/frontend/features/factory/taskBrief.ts`

A task for its reader, as markdown (the task view's Brief pane). Consumes the core's task and its timeline…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/TaskHandoff.tsx`](TaskHandoff.tsx.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`taskBrief`](#interface-taskBrief) | function | ×2 | ×2 |  | `src/frontend/features/factory/taskBrief.ts:43-55` |

<a id="interface-taskBrief"></a>

**`taskBrief`** · `src/frontend/features/factory/taskBrief.ts:43-55` · function · ×2 files · ×2 uses

```ts
export function taskBrief(task: Pick<FactoryTask, "state" | "interrupted" | "question">, entries: readonly FactoryTimelineEntry[]): string
```
