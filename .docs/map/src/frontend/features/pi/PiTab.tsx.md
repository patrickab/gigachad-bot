# `src/frontend/features/pi/PiTab.tsx`

The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one

This is where the parts of an agent conversation come together: transcript, composer, factory panel, side questions, browser, preview, findings and workspace controls. Without a thread it is the launcher, where a person picks agent, folder, branch, host and model, and the first message creates the thread. A tab that still names an old Pi session is handed to the legacy view.

Consumes:
- The engine's catalog of harnesses and their models
- The backend's thread defaults for a folder and the picked agent, and the folder's branches
- The live thread state and one hook per feature of the thread tab
- The user settings for the launch model and the most recently used model

Provides:
- The agent tab for a view naming a repository and optionally a thread or old session
- The harness choice an empty chat uses to start an agent instead of a chat
- A failed start shows its reason and keeps the draft
- The start of the `new_session` performance record at the launcher's send, after any setup question; the thread view ends it once it is ready for the first message

Invariants:
- A streamed text delta must not re-render the top bar or the composer: hooks that read transcript items stay outside the thread tab's own component
- The launcher sends a model only when it was picked, kept as launch model, came from the chat or is the last used one
- The last used model is not sent when the project or the picked agent sets a model
- The first message is kept across the switch from launcher to thread and sent once the thread is read

State:
- The first message of a thread just created
- The launcher's picks of agent, branch and model, which travel to another folder's launcher with the carried draft
- The picked launch harness, in a per-user setting

Facts:
- The thread view is keyed by thread id, so showing another thread in a tab remounts it and every panel hook
- The markdown renderer is requested as soon as a thread tab mounts
- A message sent before the branches were read waits for them; one that would carry the last used model also waits for the defaults, and starts no thread if they cannot be read
- While a picked agent's defaults are unread no model shows
- A stored harness that is no longer offered falls back to Pi without changing the setting
- The view-change callback goes through a ref, so the function that opens a thread stays the same
- A kept Claude `launch_model` starts on Pi's `anthropic/<slug>` (`choiceOnServedHarness`), and the stored setting stays until the user picks

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/markdown/loadRenderer.ts`](../../components/content/markdown/loadRenderer.ts.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/conversation/ComposerDock.tsx`](../conversation/ComposerDock.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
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
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](frontThread.ts.md)
- [`src/frontend/features/pi/piModels.ts`](piModels.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useThreadWork.ts`](useThreadWork.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](useThreadWorkspace.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadBranches.ts`](../threads/useThreadBranches.ts.md)
- [`src/frontend/features/threads/useThreadShell.ts`](../threads/useThreadShell.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../../hooks/usePlainKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`newThreadSessionKey`](#interface-newThreadSessionKey) | function | ×2 | ×3 | The composer key of the launcher in `repo`. | `src/frontend/features/pi/PiTab.tsx:129-131` |
| [`CarriedDraft`](#interface-CarriedDraft) | interface | ×1 | ×2 | What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. | `src/frontend/features/pi/PiTab.tsx:75-86` |
| [`LaunchHarness`](#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:89-96` |
| [`PiTab`](#interface-PiTab) | function | ×1 | ×2 | A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a… | `src/frontend/features/pi/PiTab.tsx:146-185` |
| [`ThreadTab`](#interface-ThreadTab) | function | ×1 | ×1 | A Pi tab's thread with every part of the Pi tab: its controls in the tab's top bar, its agent, the repo, its state and… | `src/frontend/features/pi/PiTab.tsx:209-254` |
| [`UPLOAD_RUNNING`](#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:72` |
| [`useLaunchHarness`](#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, picked in the model dropdown's Manage models. | `src/frontend/features/pi/PiTab.tsx:107-126` |

<a id="interface-newThreadSessionKey"></a>

**`newThreadSessionKey`** · `src/frontend/features/pi/PiTab.tsx:129-131` · function · ×2 files · ×3 uses

```tsx
export function newThreadSessionKey(repo: string): string
```

The composer key of the launcher in `repo`.

<a id="interface-CarriedDraft"></a>

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:75-86` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store.

<a id="interface-LaunchHarness"></a>

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:89-96` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

<a id="interface-PiTab"></a>

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:146-185` · function · ×1 files · ×2 uses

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

A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.

- A tab with a thread shows it (`ThreadTab`); one still naming a Pi session from before agent threads shows `LegacySessionTab`
- A tab without either is the new-thread launcher (`NewThreadTab`); its first send creates the thread, reports it through
  `onViewChange` and is sent once the thread is read
- `carried` goes into the launcher once, then `onCarriedTaken`; `onFolder` takes a folder picked there (null: back to the chat), with the images to carry

<a id="interface-ThreadTab"></a>

**`ThreadTab`** · `src/frontend/features/pi/PiTab.tsx:209-254` · function · ×1 files · ×1 uses

```tsx
export function ThreadTab({ threadId, repo, slots, modelProps, firstSubmit = null, onFirstSubmitted, openThread, insertion, onInserted, ...fileChat }: {
  threadId: string
  repo: string
  slots: PiTopBarSlots
  modelProps: PiCatalogProps
  firstSubmit?: PiSubmit | null
  onFirstSubmitted?: () => void
  openThread: (threadId: string) => void
} & Pick<ThreadViewProps, "insertion" | "onInserted" | "outgoing" | "lead" | "onLeadSent">)
```

A Pi tab's thread with every part of the Pi tab: its controls in the tab's top bar, its agent, the repo, its state and its workspace's controls
left in the composer's row, cost and cache share right; /btw, browser, preview and workspace diff panels beside it. `openThread` puts a thread a turn action opened in its place.

<a id="interface-UPLOAD_RUNNING"></a>

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:72` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

<a id="interface-useLaunchHarness"></a>

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:107-126` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, picked in the model dropdown's Manage models.

The pick is the user's `launch_model` setting: every launcher on every device shares it, and it stays until another harness is picked. Pi is the default.
A kept harness the engine no longer offers falls back to Pi; a kept Claude harness choice starts on Pi's listed `anthropic/<slug>`
(`choiceOnServedHarness`), the setting itself stays until the user picks.
