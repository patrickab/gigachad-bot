# `src/frontend/features/factory/TaskSession.tsx`

?

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](../pi/PiTranscript.tsx.md)
- [`src/frontend/features/pi/transcript.ts`](../pi/transcript.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskSession`](#interface-TaskSession) | function | ×2 | ×2 | A task's coder session as the question and answer cards of a Pi session. | `src/frontend/features/factory/TaskSession.tsx:11-14` |

<a id="interface-TaskSession"></a>

**`TaskSession`** · `src/frontend/features/factory/TaskSession.tsx:11-14` · function · ×2 files · ×2 uses

```tsx
export function TaskSession({ transcript }: { transcript: Transcript | null })
```

A task's coder session as the question and answer cards of a Pi session.
