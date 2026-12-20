# `src/frontend/features/factory/TaskSession.tsx`

A factory agent's session, read-only, drawn by the thread view's transcript (`features/pi/ThreadTranscript`), so there…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskSession`](#interface-TaskSession) | function | ×2 | ×2 | A factory agent's session as the question and answer cards of a thread. | `src/frontend/features/factory/TaskSession.tsx:12-15` |

<a id="interface-TaskSession"></a>

**`TaskSession`** · `src/frontend/features/factory/TaskSession.tsx:12-15` · function · ×2 files · ×2 uses

```tsx
export function TaskSession({ transcript }: { transcript: Transcript | null })
```

A factory agent's session as the question and answer cards of a thread.
