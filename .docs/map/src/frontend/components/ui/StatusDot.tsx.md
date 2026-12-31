# `src/frontend/components/ui/StatusDot.tsx`

The small coloured dot showing whether something is idle, working, waiting on the user, done or failed.

Provides:
- One set of status meanings and colours for the places that use it; the plan tree's marks and the brainstorm's needs-you dot draw their own
- A hollow variant that draws only the ring in the same colour
- A large variant that marks a supervisor
- An optional sign inside a dot, for places where colour alone must not tell the state
- A progress arc around the dot

Invariants:
- The caller's `className` comes last in the merged classes, so that a size in it wins over the default and the large one

Facts:
- Hidden from screen readers unless given a `label`: without one the state must also be given as text beside it
- At its default size a sign inside is too small to read: give a larger size with it
- With a progress arc, the hollow variant and the sign have no effect

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/ConnectionStatus.tsx`](ConnectionStatus.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](../../features/factory/panel/planGraph/StateDot.tsx.md)
- [`src/frontend/features/factory/panel/waveTone.ts`](../../features/factory/panel/waveTone.ts.md)
- [`src/frontend/features/factory/states.ts`](../../features/factory/states.ts.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../../features/mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../features/mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../../features/mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](../../features/mobile/thread/ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../../features/mobile/thread/TranscriptList.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../../features/pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadSubagents.tsx`](../../features/pi/ThreadSubagents.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../features/pi/session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../features/pi/usePiSidebar.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../../features/settings/NetworkMap.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../../features/sign-in/SignInControl.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](../../features/store/LibraryDetail.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../features/threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](../../features/zettelkasten/Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StatusDot`](#interface-StatusDot) | function | ×33 | ×42 |  | `src/frontend/components/ui/StatusDot.tsx:51-91` |
| [`StatusTone`](#interface-StatusTone) | type | ×13 | ×16 | `attention` waits on the user, `decision` on a choice of theirs, `landing` is finished work under review or merge. | `src/frontend/components/ui/StatusDot.tsx:6` |

<a id="interface-StatusDot"></a>

**`StatusDot`** · `src/frontend/components/ui/StatusDot.tsx:51-91` · function · ×33 files · ×42 uses

```tsx
export function StatusDot({ tone, hollow = false, large = false, share = 0, label, icon: Icon, className }: {
  tone: StatusTone
  /** Draws only the ring. */
  hollow?: boolean
  large?: boolean
  /** Progress from 0 to 1, drawn as an arc around the dot. With one, `hollow` and `icon` have no effect. */
  share?: number
  /** A sign inside the dot, where colour alone must not tell the state. It needs a larger size in `className`. */
  icon?: LucideIcon
  className?: string
  /** Says the state to a screen reader, where no text beside the dot does. */
  label?: string
})
```

<a id="interface-StatusTone"></a>

**`StatusTone`** · `src/frontend/components/ui/StatusDot.tsx:6` · type · ×13 files · ×16 uses

```tsx
export type StatusTone
```

`attention` waits on the user, `decision` on a choice of theirs, `landing` is finished work under review or merge.
