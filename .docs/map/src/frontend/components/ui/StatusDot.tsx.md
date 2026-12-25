# `src/frontend/components/ui/StatusDot.tsx`

The small coloured dot showing whether something is idle, working, waiting on the user, done or failed.

Provides:
- One set of status meanings and colours for the places that use it; the plan tree's marks and the brainstorm's needs-you dot draw their own
- A hollow variant that draws only the ring in the same colour
- A large variant that marks a supervisor
- An optional sign inside a dot, for places where colour alone must not tell the state

Invariants:
- The caller's `className` comes last in the merged classes, so that a size in it wins over the default and the large one

Facts:
- Hidden from screen readers: the state must also be given as text beside it
- At its default size a sign inside is too small to read: give a larger size with it

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/ConnectionStatus.tsx`](ConnectionStatus.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](../../features/chat/composer/ChatInput.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../features/factory/states.ts.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../../features/mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionList.tsx`](../../features/mobile/sessions/SessionList.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../features/mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../../features/mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](../../features/mobile/thread/ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../../features/mobile/thread/TranscriptList.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](../../features/pi/BrainstormCards.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../../features/pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../features/threads/threadSessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StatusDot`](#interface-StatusDot) | function | ×22 | ×27 | Small state dot: faint when nothing runs, pulsing while something works, solid ink when it waits on the user, danger on… | `src/frontend/components/ui/StatusDot.tsx:26-28` |
| [`StatusTone`](#interface-StatusTone) | type | ×9 | ×12 |  | `src/frontend/components/ui/StatusDot.tsx:3` |

<a id="interface-StatusDot"></a>

**`StatusDot`** · `src/frontend/components/ui/StatusDot.tsx:26-28` · function · ×22 files · ×27 uses

```tsx
export function StatusDot({ tone, hollow = false, large = false }: { tone: StatusTone; hollow?: boolean; large?: boolean })
```

Small state dot: faint when nothing runs, pulsing while something works, solid ink when it waits on the user, danger on failure, pulsing yellow while finished work is reviewed or merged. `hollow` draws only its ring, `large` marks a supervisor.

<a id="interface-StatusTone"></a>

**`StatusTone`** · `src/frontend/components/ui/StatusDot.tsx:3` · type · ×9 files · ×12 uses

```tsx
export type StatusTone
```
