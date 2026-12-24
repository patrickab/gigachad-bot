# `src/frontend/features/factory/AgentPanel.tsx`

Side panel of a factory task: what its coding agent did, and a box to send that agent a message

Lets the user steer a background coding agent without leaving the task's screen. A message goes to the factory, which starts new rounds on a resting task, hands it to a running coder as a follow-up, or takes it as the answer to the coder's open question.

Consumes:
- Factory command `tasks.message`, which takes text only: attached images travel as host paths appended to the text
- Timeline entries and their read error from the owner, because the diff follows the same entries

Provides:
- Tells the owner once the factory accepted a message, so the task list is read again

Invariants:
- The box is enabled only while the factory accepts `tasks.message` for the task; the panel does not derive that from the state

State:
- Unsent text and picked images live in the component: closing the panel discards them

Facts:
- The text and images are cleared only after the factory took the message, so a failed send keeps the draft
- The doc comment says a merge request gets no message box, but the code always draws it

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/Composer.tsx`](../../components/ui/Composer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](TaskTimeline.tsx.md)
- [`src/frontend/features/factory/requestImages.tsx`](requestImages.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentPanel`](#interface-AgentPanel) | function | ×1 | ×1 | A task's agent in the tab's file panel, beside the diff: its timeline and a message box to the coder, none for a merge… | `src/frontend/features/factory/AgentPanel.tsx:26-66` |

<a id="interface-AgentPanel"></a>

**`AgentPanel`** · `src/frontend/features/factory/AgentPanel.tsx:26-66` · function · ×1 files · ×1 uses

```tsx
export function AgentPanel({ task, entries, timelineError, canMessage, onSent, onClose }: {
  task: FactoryTask
  entries: readonly FactoryTimelineEntry[]
  timelineError: string
  canMessage: boolean
  onSent: () => void
  onClose: () => void
})
```

A task's agent in the tab's file panel, beside the diff: its timeline and a message box to the coder, none for a
merge request (no coder runs it).

- The timeline comes from `entries` (the owner reads them, the diff follows them too)
- A message goes to the core (`tasks.message`): a resting task runs new rounds, a running coder gets it as a
  follow-up. Images (picked or pasted) are stored on the host and their paths join the text. Enter sends, Shift+Enter adds a line; disabled while `canMessage` is false (the core refuses `tasks.message`). In
  `waiting_answer` the message answers the coder's question
- `onSent` runs after the core took a message, so the owner reads the task again
