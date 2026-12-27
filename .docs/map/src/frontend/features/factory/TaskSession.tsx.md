# `src/frontend/features/factory/TaskSession.tsx`

Read-only view of a factory agent's session, drawn like a normal chat thread, or a message why it shows none

Reuses the thread transcript, so factory sessions and chat threads have one rendering. Shown in the desktop task screen and in the floating agent window; the phone draws the same read with its own transcript.

Consumes:
- The session as last read by the owner: transcript and error; what stands in for a missing transcript comes from `useTaskSession.ts`

Provides:
- The error of a failed read: in the place of the transcript while none is held, above it otherwise
- A message in place of an empty pane when the session holds no messages

Facts:
- An owner that also shows the session's error shows it twice
- File links in the transcript deliberately open nothing

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/useTaskSession.ts`](useTaskSession.ts.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskSession`](#interface-TaskSession) | function | ×2 | ×2 | A factory agent's session as the question and answer cards of a thread, or why there are none. | `src/frontend/features/factory/TaskSession.tsx:15-28` |

<a id="interface-TaskSession"></a>

**`TaskSession`** · `src/frontend/features/factory/TaskSession.tsx:15-28` · function · ×2 files · ×2 uses

```tsx
export function TaskSession({ session }: { session: TaskSessionRead })
```

A factory agent's session as the question and answer cards of a thread, or why there are none.
