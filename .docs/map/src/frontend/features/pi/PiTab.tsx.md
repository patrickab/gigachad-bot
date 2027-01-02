# `src/frontend/features/pi/PiTab.tsx`

The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one

This is where the parts of an agent conversation come together: transcript, composer, side questions, browser, preview, findings, workspace controls and what the factory does for the thread. Without a thread it is the launcher, where a person picks agent, folder, branch, host and model, and the first message creates the thread. A tab that still names an old Pi session is handed to the legacy view.

Consumes:
- The engine's catalog of harnesses and their models
- The backend's thread defaults for a folder and the picked agent, and the folder's branches
- The rules for a new thread's model, creation and announcement, shared with the phone (`features/threads/threadStart`)
- The live thread state and one hook per feature of the thread tab
- The user settings for the launch model and the most recently used model

Provides:
- The agent tab for a view naming a repository and optionally a thread or old session
- The harness choice an empty chat uses to start an agent instead of a chat
- A failed start shows its reason and keeps the draft
- In a repository whose factory is not set up, the first message asks the setup question before the thread is created, unless a branch was picked or the question was put off; closing it refuses the send
- While the launcher's first message is typed, the announcement of the thread about to be started, so the backend prepares it
- The start of the `new_session` performance record at the launcher's send, after any setup question; the thread view ends it once it is ready for the first message
- The editors of a thread's view count as inside the thread's id, so `saveOpenDocument(threadId)` saves them

Invariants:
- A streamed text delta must not re-render the top bar or the composer: hooks that read transcript items stay outside the thread tab's own component
- The launcher sends a model only when it was picked, kept as launch model, came from the chat or is the last used one
- The last used model is not sent when the project or the picked agent sets a model
- The first message is kept across the switch from launcher to thread and sent once the thread is read
- The announced and the created thread come from the same function, so that the prepared one fits the one started
- Whoever shows another thread in a thread view's place saves that thread's editors first

State:
- The first message of a thread just created
- The launcher's picks of agent, branch and model; agent and model travel to another folder's launcher with the carried draft
- The picked launch harness, in a per-user setting

Facts:
- A start is announced only once the box holds text, the branches were read, the harness catalog lists something and the model to send is settled: the defaults are read or do not decide it
- The thread view is keyed by thread id, so showing another thread in a tab remounts it and every panel hook
- A thread tab is wrapped in `ReadsAfterFirstPaint`: reads under it that ask `useAreReadsDue`, the polling hooks among them, wait for its first paint, so what that paint shows must be read by one that does not
- After a shown setup question a prompt's `send` performance record is started again, before `new_session`, so the wait for the answer is not counted and the creation keeps that trace
- The markdown renderer is requested as soon as a thread tab mounts
- A message sent before the branches were read waits for them; one that would carry the last used model also waits for the defaults, and starts no thread if they cannot be read
- While a picked agent's defaults are unread, only a picked model, the kept launch model or the chat's shows
- A stored harness that is no longer offered falls back to Pi without changing the setting
- The view-change callback goes through a ref, so the function that opens a thread stays the same
- A kept Claude `launch_model` starts on Pi's `anthropic/<slug>` (`choiceOnServedHarness`), and the stored setting stays until the user picks

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/markdown/loadRenderer.ts`](../../components/content/markdown/loadRenderer.ts.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/FirstPaintContext.tsx`](../../contexts/FirstPaintContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/conversation/ComposerDock.tsx`](../conversation/ComposerDock.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](../editor/openDocuments.ts.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`](../factory/panel/setup/FactorySetupDialog.tsx.md)
- [`src/frontend/features/factory/panel/setup/useSetupQuestion.ts`](../factory/panel/setup/useSetupQuestion.ts.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](AgentPicker.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](HostPicker.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/WorktreeNote.tsx`](WorktreeNote.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](frontThread.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](useThreadWorkspace.tsx.md)
- [`src/frontend/features/threads/previewPick.ts`](../threads/previewPick.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/threadStart.tsx`](../threads/threadStart.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadBranches.ts`](../threads/useThreadBranches.ts.md)
- [`src/frontend/features/threads/useThreadShell.ts`](../threads/useThreadShell.ts.md)
- [`src/frontend/features/threads/useThreadWork.ts`](../threads/useThreadWork.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../../hooks/usePlainKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CarriedDraft`](#interface-CarriedDraft) | interface | ×1 | ×2 | The start choices a folder pick brings into the launcher; the composer's draft moves through its store. | `src/frontend/features/pi/PiTab.tsx:62-70` |
| [`LaunchHarness`](#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:73-80` |
| [`PiTab`](#interface-PiTab) | function | ×1 | ×2 | The thread of `view`, its Pi session, or else the new-thread launcher, with the controls in the tab's top bar `slots`.… | `src/frontend/features/pi/PiTab.tsx:115-154` |
| [`ThreadTab`](#interface-ThreadTab) | function | ×1 | ×1 | A thread with the Pi tab's top bar, composer row and side panels. `saveOpenDocument(threadId)` saves its editors:… | `src/frontend/features/pi/PiTab.tsx:172-217` |
| [`UPLOAD_RUNNING`](#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:59` |
| [`useLaunchHarness`](#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, from the user's `launch_model` setting. Pi without one, or when its… | `src/frontend/features/pi/PiTab.tsx:86-104` |

<a id="interface-CarriedDraft"></a>

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:62-70` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

The start choices a folder pick brings into the launcher; the composer's draft moves through its store.

<a id="interface-LaunchHarness"></a>

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:73-80` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

<a id="interface-PiTab"></a>

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:115-154` · function · ×1 files · ×2 uses

```tsx
export function PiTab({ view, onViewChange, modelProps, slots = NO_SLOTS, carried = null, onCarriedTaken, onFolder, onOpenThread }: {
  view: PiView
  onViewChange: (view: PiView) => void
  modelProps: PiCatalogProps
  slots?: PiTopBarSlots
  carried?: CarriedDraft | null
  onCarriedTaken?: () => void
  onFolder: (folder: string | null, draft: CarriedDraft) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

The thread of `view`, its Pi session, or else the new-thread launcher, with the controls in the tab's top bar `slots`.
`carried` goes into the launcher once, then `onCarriedTaken`; `onFolder` takes a folder picked there (null: back to the chat).

<a id="interface-ThreadTab"></a>

**`ThreadTab`** · `src/frontend/features/pi/PiTab.tsx:172-217` · function · ×1 files · ×1 uses

```tsx
export function ThreadTab({ threadId, repo, slots, modelProps, firstSubmit = null, onFirstSubmitted, insertion, onInserted, ...fileChat }: {
  threadId: string
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  firstSubmit?: PiSubmit | null
  onFirstSubmitted?: () => void
} & Pick<ThreadViewProps, "insertion" | "onInserted" | "outgoing" | "lead" | "onLeadSent">)
```

A thread with the Pi tab's top bar, composer row and side panels. `saveOpenDocument(threadId)` saves its editors: whoever shows another thread in its place does that first.

<a id="interface-UPLOAD_RUNNING"></a>

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:59` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

<a id="interface-useLaunchHarness"></a>

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:86-104` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, from the user's `launch_model` setting.
Pi without one, or when its harness is no longer offered.
