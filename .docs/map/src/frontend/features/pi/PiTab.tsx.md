# `src/frontend/features/pi/PiTab.tsx`

A Pi tab: its session view (transcript, composer with the subagent roster, the factory panel in its own error boundary)…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/chat/ComposerDock.tsx`](../chat/ComposerDock.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](BtwPanel.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/HeldSession.tsx`](HeldSession.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)
- [`src/frontend/features/pi/SubagentRoster.tsx`](SubagentRoster.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/outbox.ts`](outbox.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/sessionStore.ts`](sessionStore.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/pi/usePiRestart.ts`](usePiRestart.ts.md)
- [`src/frontend/features/pi/usePiSession.ts`](usePiSession.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](useSessionWaves.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiLaunch`](#interface-PiLaunch) | interface | ×2 | ×2 | First message of a Pi tab started from a chat, sent once the tab's session is ready. | `src/frontend/features/pi/PiTab.tsx:45-51` |
| [`PiSessionView`](#interface-PiSessionView) | function | ×1 | ×1 | One open Pi session: its header (`renderHeader`), transcript and composer, shared by Pi tabs, the `/pi` page and… | `src/frontend/features/pi/PiTab.tsx:226-422` |
| [`PiTab`](#interface-PiTab) | function | ×1 | ×1 | A Pi tab: the session `view` names in its repo, laid out like a chat, with its controls in the tab's top bar `slots`… | `src/frontend/features/pi/PiTab.tsx:440-635` |
| [`PiFork`](#interface-PiFork) | interface | ×0 | ×0 | Where a branch starts: the session file and the last entry it keeps (D11). | `src/frontend/features/pi/PiTab.tsx:54-57` |
| [`clampThinking`](#interface-clampThinking) | function | ×0 | ×0 | `level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns… | `src/frontend/features/pi/PiTab.tsx:135-138` |
| [`piLeftOnDisk`](#interface-piLeftOnDisk) | function | ×0 | ×0 | The notice of a turn delete whose cleanup could not remove `paths` (pastes, media hashes). | `src/frontend/features/pi/PiTab.tsx:85-88` |
| [`piTurnError`](#interface-piTurnError) | function | ×0 | ×0 | The sentence a refused or failed turn delete shows: a 409's reason in words, any other failure's reason as it came. | `src/frontend/features/pi/PiTab.tsx:75-82` |
| [`useNewSessionModels`](#interface-useNewSessionModels) | function | ×0 | ×0 | Models a new session may start on (`/api/models/pi`), as Pi names them, and each one's thinking ladder by… | `src/frontend/features/pi/PiTab.tsx:115-132` |
| [`withLead`](#interface-withLead) | function | ×0 | ×0 | `text` led by `lead` and a blank line, unless there is no lead or `text` is a Pi command (`/name`), which must stay… | `src/frontend/features/pi/PiTab.tsx:141-144` |

<a id="interface-PiLaunch"></a>

**`PiLaunch`** · `src/frontend/features/pi/PiTab.tsx:45-51` · interface · ×2 files · ×2 uses

```tsx
export interface PiLaunch
```

First message of a Pi tab started from a chat, sent once the tab's session is ready.

<a id="interface-PiSessionView"></a>

**`PiSessionView`** · `src/frontend/features/pi/PiTab.tsx:226-422` · function · ×1 files · ×1 uses

```tsx
export function PiSessionView({ sessionId, cwd, files, renderHeader, composerLeading, composerTrailing, firstSubmit, onFirstSubmitted, pendingPrompt, onPromptShown, onBranch, insertion, onInserted, lead, onLeadSent, docked = false, reopen }: {
  sessionId: string
  cwd: string
  files: PiFileScope
  renderHeader: (header: PiSessionHeader) => ReactNode
  composerLeading?: (header: PiSessionHeader) => ReactNode
  composerTrailing?: (header: PiSessionHeader) => ReactNode
  firstSubmit?: PiSubmit | null
  onFirstSubmitted?: () => void
  /** The chat-launched prompt, shown as a card until the transcript holds it; `onPromptShown` tells the owner it does */
  pendingPrompt?: string | null
  onPromptShown?: () => void
  onBranch?: (fork: PiFork) => Promise<void>
  insertion?: PiInsertion | null
  onInserted?: () => void
  lead?: string
  onLeadSent?: () => void
  docked?: boolean
  reopen?: () => Promise<unknown>
})
```

One open Pi session: its header (`renderHeader`), transcript and composer, shared by Pi tabs, the `/pi` page and workbench chats.

- Laid out like a chat: the composer floats over the transcript's column, a session without turns lifts it under the greeting
- The owner opens the session: a coding tab through `/api/pi/sessions`, a workbench chat through `/api/workbench/chat`
- File links resolve against `cwd` and open in the file panel, `@` completes the files of `files` (a repo, or a chat's folder)
- `firstSubmit` runs once the session attaches, then reported through `onFirstSubmitted`
- `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
- `lead` leads the next prompt once (a PDF chat's `Text: <path>`, a renamed file's new path), `onLeadSent` follows. Commands never carry it
- Each settled turn branches through `onBranch` (D11); a failed branch shows as a notice
- A turn's delete and edit rewrite the session file (`deletePiTurn`), the transcript follows the host's resync. An edit then
  sends its text with the turn's images; a refusal shows as a notice, a failed send puts the text into the composer
- A closed session's reason shows with the composer's notices
- `docked` keeps the composer at the bottom of an empty session, without the greeting (a side panel)
- `composerLeading` renders the composer's controls after its "+" menu from the header
- `composerTrailing` renders the readout before the dictation button
- Under an agent window host the session's factory (brainstorm with fast-lane tasks, analytics) is the file panel's Factory tab, which the top
  bar's Factory button reveals
- `reopen` (opens the session again, starting a new child) offers Restart Pi, bound to Alt+R while the tab is in front (`usePiRestart`)

<a id="interface-PiTab"></a>

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:440-635` · function · ×1 files · ×1 uses

```tsx
export function PiTab({ view, onViewChange, modelProps, slots = NO_SLOTS, launch = null, onLaunched }: {
  view: PiView
  onViewChange: (view: PiView) => void
  modelProps: PiCatalogProps
  slots?: PiTopBarSlots
  launch?: PiLaunch | null
  onLaunched?: () => void
})
```

A Pi tab: the session `view` names in its repo, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.

- A tab without a session shows the chat's empty state (greeting over the lifted composer) and the model and thinking level to start on
  (Pi's default model at `medium`, the models from `/api/models/pi`), its first send creates the session and reports it through
  `onViewChange`. Its draft is kept per repo, a failed start shows with the composer's notices
- The top bar picks the model from the user's catalog (`modelProps`, the chats' dropdown with Manage models) among those Pi offers, the thinking
  level from the model's ladder
- A tab with a session resumes it (spawns its Pi process when none runs), an archived one is restored first.
  One another Pi process holds shows read-only (`HeldSession`) until its "Open here" resumes it
- A turn's branch action forks the session into a new one that opens in this tab
- The repo and live dot sit in the composer's action row, where an empty chat picks its project
- `launch` (a chat's first message) starts the session like a send, then `onLaunched` clears it
- Under an agent window host, the factory work the session declared shows in the file panel's Factory tab (`PiSessionView`).
  A new brainstorm opens for the session's cwd (absolute, the core maps it to its checkout), never the view's repo, which may be a checkout name

<a id="interface-PiFork"></a>

**`PiFork`** · `src/frontend/features/pi/PiTab.tsx:54-57` · interface · ×0 files · ×0 uses

```tsx
export interface PiFork
```

Where a branch starts: the session file and the last entry it keeps (D11).

<a id="interface-clampThinking"></a>

**`clampThinking`** · `src/frontend/features/pi/PiTab.tsx:135-138` · function · ×0 files · ×0 uses

```tsx
export function clampThinking(level: string, levels: string[]): string
```

`level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns thinking off).

<a id="interface-piLeftOnDisk"></a>

**`piLeftOnDisk`** · `src/frontend/features/pi/PiTab.tsx:85-88` · function · ×0 files · ×0 uses

```tsx
export function piLeftOnDisk(paths: string[]): string
```

The notice of a turn delete whose cleanup could not remove `paths` (pastes, media hashes).

<a id="interface-piTurnError"></a>

**`piTurnError`** · `src/frontend/features/pi/PiTab.tsx:75-82` · function · ×0 files · ×0 uses

```tsx
export function piTurnError(reason: unknown): string
```

The sentence a refused or failed turn delete shows: a 409's reason in words, any other failure's reason as it came.

<a id="interface-useNewSessionModels"></a>

**`useNewSessionModels`** · `src/frontend/features/pi/PiTab.tsx:115-132` · function · ×0 files · ×0 uses

```tsx
export function useNewSessionModels(enabled: boolean): { models: PiModel[]; levels: Map<string, string[]>; defaultLevels: string[]; settled: boolean }
```

Models a new session may start on (`/api/models/pi`), as Pi names them, and each one's thinking ladder by `<provider>/<id>`. Empty until loaded or
when pi-host is offline.

`defaultLevels` (for Pi's default model, whose ladder the catalog does not name) is the longest ladder: Pi clamps a level its model lacks.

<a id="interface-withLead"></a>

**`withLead`** · `src/frontend/features/pi/PiTab.tsx:141-144` · function · ×0 files · ×0 uses

```tsx
export function withLead(text: string, lead: string | undefined): string
```

`text` led by `lead` and a blank line, unless there is no lead or `text` is a Pi command (`/name`), which must stay first.
