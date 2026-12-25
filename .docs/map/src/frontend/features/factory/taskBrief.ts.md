# `src/frontend/features/factory/taskBrief.ts`

Writes a factory task up as readable text: its request, final message and what was said to and by its coder

Gives a reader the story of a task without its full session. The text appears in the task screen's brief pane and in the floating agent window.

Consumes:
- The task's timeline entries in append order, and its state and open question
- The coder's last message as the factory answers it, passed in by the owner

Provides:
- Markdown with the brief, the final message once finished, an open question, then all messages oldest first

Facts:
- The final message is not taken from the timeline: its last coder entry can be a commit message the coder was asked for
- The first user entry is skipped as a message because it is the request already shown as the brief
- Of several coder messages in a row only the last one counts, as the one that ended the turn
- Failed gates and reviews without an approval, also those that ended without a verdict, are listed as messages to the coder; a failed gate shows its last 15 lines

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/detail-text.ts`](../../lib/factory-answers/detail-text.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`taskBrief`](#interface-taskBrief) | function | ×3 | ×3 | `task` as markdown; `lastMessage` is the core's, shown as the final message once the task is finished. | `src/frontend/features/factory/taskBrief.ts:9-16` |

<a id="interface-taskBrief"></a>

**`taskBrief`** · `src/frontend/features/factory/taskBrief.ts:9-16` · function · ×3 files · ×3 uses

```ts
export function taskBrief(
  task: Pick<FactoryTask, "state" | "interrupted" | "question">,
  lastMessage: string | null,
  entries: readonly FactoryTimelineEntry[],
): string
```

`task` as markdown; `lastMessage` is the core's, shown as the final message once the task is finished.
