# `src/frontend/features/pi`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`tools/`](pi/tools.md)                                        | ? |
| [`AgentLine.tsx`](pi/AgentLine.tsx.md)                         | One-line agent row: role, name, then tier, tokens in/out and cost; the whole row opens the agent window. |
| [`BrainstormCards.tsx`](pi/BrainstormCards.tsx.md)             | The Brainstorm tab's flat cards (contract brainstorm-overview) and the record pieces its documents… |
| [`BrainstormDiffNotice.tsx`](pi/BrainstormDiffNotice.tsx.md)   | Renders the Pi custom message `brainstorm-diff` (the brainstorm logs the supervisor received at a turn) as a collapsed… |
| [`BrainstormDocument.tsx`](pi/BrainstormDocument.tsx.md)       | One idea's or plan's document in the Brainstorm panel (contract brainstorm-document): a written page in place of the… |
| [`BtwPanel.tsx`](pi/BtwPanel.tsx.md)                           | ? |
| [`ContextUsagePopover.tsx`](pi/ContextUsagePopover.tsx.md)     | ? |
| [`DecideInbox.tsx`](pi/DecideInbox.tsx.md)                     | The Factory sidebar's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding… |
| [`DecidedForYou.tsx`](pi/DecidedForYou.tsx.md)                 | The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api, `GET… |
| [`FactoryCard.tsx`](pi/FactoryCard.tsx.md)                     | ? |
| [`FactoryDocs.tsx`](pi/FactoryDocs.tsx.md)                     | The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map… |
| [`FactoryNotices.tsx`](pi/FactoryNotices.tsx.md)               | ? |
| [`FactoryRelease.tsx`](pi/FactoryRelease.tsx.md)               | The Factory sidebar's release indicator: whether the running factory is behind its repository's master, and promoting… |
| [`FactorySidebar.tsx`](pi/FactorySidebar.tsx.md)               | The factory panel of a factory Pi session, the first pinned tab of the tab's file panel: tabs Plans (the brainstorm),… |
| [`FactoryTool.tsx`](pi/FactoryTool.tsx.md)                     | A `factory` tool call in a Pi transcript: its verb and params, then its result as a card, a rendered answer or text. |
| [`FoldedContext.tsx`](pi/FoldedContext.tsx.md)                 | ? |
| [`HeldMessages.tsx`](pi/HeldMessages.tsx.md)                   | ? |
| [`HeldSession.tsx`](pi/HeldSession.tsx.md)                     | ? |
| [`InsightBlockers.tsx`](pi/InsightBlockers.tsx.md)             | What blocks the factory, for the Analytics tab: failed calls, waiting share per role and the error log (contract… |
| [`InsightCharts.tsx`](pi/InsightCharts.tsx.md)                 | Graphical charts for the Factory sidebar's Analytics tab: horizontal bars, bars switchable to box plots, stacked bars… |
| [`InsightContext.tsx`](pi/InsightContext.tsx.md)               | The Analytics tab's context views (contract insights-metrics-ui): whether a role's context can be cache-optimised. |
| [`InsightRuntime.tsx`](pi/InsightRuntime.tsx.md)               | The Analytics tab's runtime views (contract insights-metrics-ui): where a scope's wall time went, and how parallel it… |
| [`InsightSpecifications.tsx`](pi/InsightSpecifications.tsx.md) | The Analytics tab's specifications table (contract insights-metrics-ui): each specification's inputs beside its outcome. |
| [`InsightSwimlanes.tsx`](pi/InsightSwimlanes.tsx.md)           | Swimlanes of one wave's agents on a shared time axis, grouped by role, for the Analytics tab's "Where the time went". |
| [`MemoryTool.tsx`](pi/MemoryTool.tsx.md)                       | ? |
| [`PiComposer.tsx`](pi/PiComposer.tsx.md)                       | The Pi tab's composer: `ChatInput` wired to a Pi session (prompts, `!` commands, steering and follow-ups, dialogs,… |
| [`PiSearchBar.tsx`](pi/PiSearchBar.tsx.md)                     | ? |
| [`PiSessionPicker.tsx`](pi/PiSessionPicker.tsx.md)             | ? |
| [`PiSessionPreview.tsx`](pi/PiSessionPreview.tsx.md)           | ? |
| [`PiTab.tsx`](pi/PiTab.tsx.md)                                 | A Pi tab: its session view (transcript, composer with the subagent roster, the factory panel in its own error boundary)… |
| [`PiTopBar.tsx`](pi/PiTopBar.tsx.md)                           | A Pi tab's top bar and composer readouts: model and thinking controls, context use, session cost and cache share, the… |
| [`PiTranscript.tsx`](pi/PiTranscript.tsx.md)                   | ? |
| [`PiWorkspacePicker.tsx`](pi/PiWorkspacePicker.tsx.md)         | ? |
| [`PlanTree.tsx`](pi/PlanTree.tsx.md)                           | A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and… |
| [`PrunedContext.tsx`](pi/PrunedContext.tsx.md)                 | ? |
| [`RepoWiki.tsx`](pi/RepoWiki.tsx.md)                           | The wiki view of a repository's `.docs` (./repoWiki): opened from the repo label in a Pi composer (./PiTopBar), shown… |
| [`ShellNotices.tsx`](pi/ShellNotices.tsx.md)                   | ? |
| [`SubagentMessages.tsx`](pi/SubagentMessages.tsx.md)           | ? |
| [`SubagentRoster.tsx`](pi/SubagentRoster.tsx.md)               | ? |
| [`VideoPreview.tsx`](pi/VideoPreview.tsx.md)                   | ? |
| [`WaveAnalytics.tsx`](pi/WaveAnalytics.tsx.md)                 | The Factory sidebar's Analytics tab: the factory's `insights` answer for all waves or one. |
| [`agentWindow.ts`](pi/agentWindow.ts.md)                       | Opens an agent's floating window by its factory handle (`coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ...). |
| [`agentsTable.ts`](pi/agentsTable.ts.md)                       | Agents table model: columns, cell texts, sort, hidden columns and order of the stored view (no React); `tier` is the… |
| [`brainstormDocument.ts`](pi/brainstormDocument.ts.md)         | The Brainstorm panel's documents (contract brainstorm-document): one idea's or plan's page, derived from the sections… |
| [`brainstormOverview.ts`](pi/brainstormOverview.ts.md)         | The Brainstorm tab's flat model (contract brainstorm-overview): every idea and plan once, as a card in one of the… |
| [`btw.ts`](pi/btw.ts.md)                                       | The `/btw` side questions of the user's Pi extension `btw` (`~/.pi/agent/extensions/btw/`, README "Contract with… |
| [`coalescer.ts`](pi/coalescer.ts.md)                           | Ported from omp-web `lib/message-update-coalescer.ts` (https://github.com/ompweb-dev/ompweb, MIT, Copyright (c) 2026… |
| [`composerInput.ts`](pi/composerInput.ts.md)                   | What a Pi composer send means (prompt, `!` command, `/compact`) and the composer's `/` and `@` suggestions, plus the… |
| [`contextUsage.ts`](pi/contextUsage.ts.md)                     | What a Pi session's context is made of, from the user's Pi extension `context-usage`… |
| [`decideInbox.ts`](pi/decideInbox.ts.md)                       | The Factory sidebar's Decide inbox model: every item that needs the owner, each once. Pure, no React; DecideInbox.tsx… |
| [`factoryCard.ts`](pi/factoryCard.ts.md)                       | The factory's card (contract `cards`, version 1): the readable form of a factory notice or `factory` tool result,… |
| [`factoryDetail.ts`](pi/factoryDetail.ts.md)                   | Pure markdown builders for the factory's agent windows (features/factory AgentWindow): an orchestrator's contracts,… |
| [`factoryView.tsx`](pi/factoryView.tsx.md)                     | ? |
| [`fastLaneCards.ts`](pi/fastLaneCards.ts.md)                   | The Plans tab's cards of fast-lane tasks: tasks started outside a plan's wave (`tasks.start`), from the parsed… |
| [`liveSession.ts`](pi/liveSession.ts.md)                       | One Pi session's live state on the page's shared pi-host socket (`piSocket.ts`): attach, replay, resync, commands,… |
| [`mapAgentView.ts`](pi/mapAgentView.ts.md)                     | What an agent loads of a repository's map (`map.agentView`), read for the Factory sidebar's Docs tab… |
| [`notifications.ts`](pi/notifications.ts.md)                   | System notifications for Pi runs, started once by `AppShell` (port of omp-web's notification rules, MIT,… |
| [`outbox.ts`](pi/outbox.ts.md)                                 | ? |
| [`piSocket.ts`](pi/piSocket.ts.md)                             | The page's single shared WebSocket to pi-host (/api/pi/ws) with per-session subscribers and reconnect. |
| [`planTree.ts`](pi/planTree.ts.md)                             | A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model). |
| [`protocol.ts`](pi/protocol.ts.md)                             | Types of the pi-host WebSocket frames the browser reads and sends, plus Pi RPC answer shapes. |
| [`renderers.ts`](pi/renderers.ts.md)                           | UI extension points of the Pi transcript (F2, F2b): native React UI for a tool or a `custom` message type. |
| [`repoWiki.ts`](pi/repoWiki.ts.md)                             | The human pages of a repository's `.docs` folder for the wiki view (./RepoWiki.tsx), read from the mounted file tree. |
| [`resync.ts`](pi/resync.ts.md)                                 | Resync of one session on the shared pi-host socket (M2, M22). |
| [`searchFocus.ts`](pi/searchFocus.ts.md)                       | The session search hit a Pi transcript is showing: the picker sets it, the transcript scrolls to and paints it,… |
| [`searchMatch.ts`](pi/searchMatch.ts.md)                       | Where a session search's query matches in a text: the browser's copy of pi-host's `findSearchMatches`… |
| [`sessionStore.ts`](pi/sessionStore.ts.md)                     | ? |
| [`sortedByValue.ts`](pi/sortedByValue.ts.md)                   | Stable sort of table rows by one sortable value; shared by the Factory sidebar's tables. |
| [`subagents.ts`](pi/subagents.ts.md)                           | The subagent roster's data: what the user's pi-subagents extension exposes over Pi RPC, folded into one row per child. |
| [`toolImages.ts`](pi/toolImages.ts.md)                         | ? |
| [`transcript.ts`](pi/transcript.ts.md)                         | ? |
| [`types.ts`](pi/types.ts.md)                                   | Pi's own message, state, model, command and extension-dialog types as the UI reads them. |
| [`useBrainstorm.ts`](pi/useBrainstorm.ts.md)                   | The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.… |
| [`useFastLaneTasks.ts`](pi/useFastLaneTasks.ts.md)             | The fast-lane cards of a repo for the Plans tab: the core's `tasks.list` as the parsed tasks, provides… |
| [`usePiRestart.ts`](pi/usePiRestart.ts.md)                     | Restart Pi: stop the session's Pi child and open the same session again in the same view, so it runs on a fresh child… |
| [`usePiSession.ts`](pi/usePiSession.ts.md)                     | ? |
| [`usePiSidebar.tsx`](pi/usePiSidebar.tsx.md)                   | The Pi sessions shown in the workspace sidebar: each repository's Sessions folder with its rows, pins and deletes. |
| [`useSearchHighlights.ts`](pi/useSearchHighlights.ts.md)       | ? |
| [`useSessionFile.ts`](pi/useSessionFile.ts.md)                 | ? |
| [`useSessionWaves.ts`](pi/useSessionWaves.ts.md)               | The data of a Pi session's factory panel. Consumes the core's `waves.list {origin}`, provides `useSessionWaves`: the… |
| [`waveAnalytics.ts`](pi/waveAnalytics.ts.md)                   | Wave analytics table model (no React): the columns of a `waves.table` answer, their cell texts and the row sort. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](chat.md)
- [`src/frontend/features/chat/composer/`](chat/composer.md)
- [`src/frontend/features/chat/messages/`](chat/messages.md)
- [`src/frontend/features/chat/preview/`](chat/preview.md)
- [`src/frontend/features/conversation/`](conversation.md)
- [`src/frontend/features/conversation/tools/`](conversation/tools.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/settings/`](settings.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/backend/`](../lib/backend.md)
- [`src/frontend/lib/backend/api/`](../lib/backend/api.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiInsertion`](pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×4 | ×5 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:72-77` |
| [`PiCatalogProps`](pi/PiTopBar.tsx.md#interface-PiCatalogProps) | type | ×3 | ×3 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:49` |
| [`formatDuration`](conversation/tools/format.ts.md#interface-formatDuration) | re-export | ×3 | ×3 | from src/frontend/features/conversation/tools/format.ts | `src/frontend/features/pi/tools/format.ts:1` |
| [`PiLaunch`](pi/PiTab.tsx.md#interface-PiLaunch) | interface | ×2 | ×2 | First message of a Pi tab started from a chat, sent once the tab's session is ready. | `src/frontend/features/pi/PiTab.tsx:45-51` |
| [`Transcript`](pi/transcript.ts.md#interface-Transcript) | interface | ×2 | ×4 | What the transcript shows: confirmed messages (persisted entries), then live ones not yet confirmed, the streaming… | `src/frontend/features/pi/transcript.ts:15-33` |
| [`piSessionItem`](pi/usePiSidebar.tsx.md#interface-piSessionItem) | function | ×2 | ×2 | The workspace item opening `session` in a pi tab of checkout `repo`. | `src/frontend/features/pi/usePiSidebar.tsx:60-62` |
| [`AgentWindowContext`](pi/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/agentWindow.ts:10` |
| [`FactoryScout`](pi/factoryDetail.ts.md#interface-FactoryScout) | interface | ×1 | ×1 | The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types. | `src/frontend/features/pi/factoryDetail.ts:12-21` |
| [`HostEvent`](pi/piSocket.ts.md#interface-HostEvent) | type | ×1 | ×1 | A host frame about no single session, e.g. `{type: "sessions_changed", sessionPaths}`. | `src/frontend/features/pi/piSocket.ts:15` |
| [`PiPanelBar`](pi/PiTopBar.tsx.md#interface-PiPanelBar) | function | ×1 | ×1 | The header of a session in a side panel (a workbench chat), ordered like a chat's top bar: live dot, thinking, model,… | `src/frontend/features/pi/PiTopBar.tsx:279-292` |
| [`PiSessionControls`](pi/PiTopBar.tsx.md#interface-PiSessionControls) | interface | ×1 | ×1 | The session's model, thinking and usage. | `src/frontend/features/pi/PiTopBar.tsx:42-46` |
| [`PiSessionHeader`](pi/PiTopBar.tsx.md#interface-PiSessionHeader) | interface | ×1 | ×1 | What a session view's header shows. | `src/frontend/features/pi/PiTopBar.tsx:67-77` |
| [`PiSessionPicker`](pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:90-189` |
| [`PiSessionView`](pi/PiTab.tsx.md#interface-PiSessionView) | function | ×1 | ×1 | One open Pi session: its header (`renderHeader`), transcript and composer, shared by Pi tabs, the `/pi` page and… | `src/frontend/features/pi/PiTab.tsx:226-425` |
| [`PiSessionsProvider`](pi/sessionStore.ts.md#interface-PiSessionsProvider) | function | ×1 | ×2 | Mounted once in `AppShell`: follows the run state of every session the page attaches, and unread marks other tabs set. | `src/frontend/features/pi/sessionStore.ts:285-300` |
| [`PiTab`](pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×1 | A Pi tab: the session `view` names in its repo, laid out like a chat, with its controls in the tab's top bar `slots`… | `src/frontend/features/pi/PiTab.tsx:443-638` |
| [`PiTranscript`](pi/PiTranscript.tsx.md#interface-PiTranscript) | function | ×1 | ×1 | Every turn as the regular chat's Q&A card in the shared `ConversationColumn` (paging, following the end, open state,… | `src/frontend/features/pi/PiTranscript.tsx:549-770` |
| [`PiWorkspacePicker`](pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:64-201` |
| [`markPiSessionRead`](pi/sessionStore.ts.md#interface-markPiSessionRead) | function | ×1 | ×1 | Clear the unread mark of `sessionId`, e.g. while it is in view. | `src/frontend/features/pi/sessionStore.ts:199-203` |
| [`observePiSocket`](pi/piSocket.ts.md#interface-observePiSocket) | function | ×1 | ×1 | Watch the socket's traffic. With `hold` the socket also stays connected while nothing is attached, so host events keep… | `src/frontend/features/pi/piSocket.ts:139-156` |
| [`orchestratorDetail`](pi/factoryDetail.ts.md#interface-orchestratorDetail) | function | ×1 | ×1 | An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked… | `src/frontend/features/pi/factoryDetail.ts:36-50` |
| [`planDetail`](pi/factoryDetail.ts.md#interface-planDetail) | function | ×1 | ×1 | The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification. | `src/frontend/features/pi/factoryDetail.ts:128-138` |
| [`reviewerDetail`](pi/factoryDetail.ts.md#interface-reviewerDetail) | function | ×1 | ×1 | A wave's reviewer: its task reviews, then its wave reviews, each with findings. | `src/frontend/features/pi/factoryDetail.ts:64-73` |
| [`scoutDetail`](pi/factoryDetail.ts.md#interface-scoutDetail) | function | ×1 | ×1 | A scout: its state, concern and questions, then its report once written. | `src/frontend/features/pi/factoryDetail.ts:109-118` |
| [`startPiNotifications`](pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the run events of the sessions this page attached; returns the stop. | `src/frontend/features/pi/notifications.ts:47-91` |
| [`transcriptOfEntries`](pi/transcript.ts.md#interface-transcriptOfEntries) | function | ×1 | ×1 | A settled transcript of persisted `entries`, as an `attached` snapshot of an idle session would give. | `src/frontend/features/pi/transcript.ts:117-119` |
| [`usePiRepositories`](pi/sessionStore.ts.md#interface-usePiRepositories) | function | ×1 | ×1 | The checkouts under `~/git` (`/api/pi/repos`), read along with the session lists: empty until a `usePiSessions` read… | `src/frontend/features/pi/sessionStore.ts:179-181` |
| [`usePiSessionStatus`](pi/sessionStore.ts.md#interface-usePiSessionStatus) | function | ×1 | ×1 | Live status of `sessionId`, idle and read for null. | `src/frontend/features/pi/sessionStore.ts:253-256` |
| [`usePiSidebar`](pi/usePiSidebar.tsx.md#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions, from the app's session store. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:209-295` |

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:72-77` · interface · ×4 files · ×5 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:49` · type · ×3 files · ×3 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

**`formatDuration`** · `src/frontend/features/pi/tools/format.ts:1` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/features/conversation/tools/format.ts`](conversation/tools/format.ts.md#interface-formatDuration)

**`PiLaunch`** · `src/frontend/features/pi/PiTab.tsx:45-51` · interface · ×2 files · ×2 uses

```tsx
export interface PiLaunch
```

First message of a Pi tab started from a chat, sent once the tab's session is ready.

**`Transcript`** · `src/frontend/features/pi/transcript.ts:15-33` · interface · ×2 files · ×4 uses

```ts
export interface Transcript
```

What the transcript shows: confirmed messages (persisted entries), then live ones not yet confirmed, the streaming reply and live tool state.

Live messages (`unconfirmed`, `optimistic`, `streaming`) are rendered after the confirmed ones and dropped once a snapshot or resync brings their entry (M2).

**`piSessionItem`** · `src/frontend/features/pi/usePiSidebar.tsx:60-62` · function · ×2 files · ×2 uses

```tsx
export function piSessionItem(session: Pick<PiSessionInfo, "sessionId">, repo: string, projectSlug: string | null): WorkspaceItem
```

The workspace item opening `session` in a pi tab of checkout `repo`.

**`AgentWindowContext`** · `src/frontend/features/pi/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`FactoryScout`** · `src/frontend/features/pi/factoryDetail.ts:12-21` · interface · ×1 files · ×1 uses

```ts
export interface FactoryScout
```

The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types.

**`HostEvent`** · `src/frontend/features/pi/piSocket.ts:15` · type · ×1 files · ×1 uses

```ts
export type HostEvent
```

A host frame about no single session, e.g. `{type: "sessions_changed", sessionPaths}`.

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:279-292` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiSessionHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The header of a session in a side panel (a workbench chat), ordered like a chat's top bar: live dot, thinking, model, then
the context readout and `actions`.

**`PiSessionControls`** · `src/frontend/features/pi/PiTopBar.tsx:42-46` · interface · ×1 files · ×1 uses

```tsx
export interface PiSessionControls extends PiModelControls
```

The session's model, thinking and usage.

**`PiSessionHeader`** · `src/frontend/features/pi/PiTopBar.tsx:67-77` · interface · ×1 files · ×1 uses

```tsx
export interface PiSessionHeader
```

What a session view's header shows.

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:90-189` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's session highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the transcripts, matches show the text they matched
- A content match lists the session's best hits, picking one opens the session at that hit (`focusPiSearchHit`)
- Picking a session opens it, or switches to the tab already showing it; Delete at the search's end archives the highlighted one, the front tab showing it falls back to the start page, the picker stays open

**`PiSessionView`** · `src/frontend/features/pi/PiTab.tsx:226-425` · function · ×1 files · ×1 uses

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

**`PiSessionsProvider`** · `src/frontend/features/pi/sessionStore.ts:285-300` · function · ×1 files · ×2 uses

```ts
export function PiSessionsProvider({ children }: { children: ReactNode })
```

Mounted once in `AppShell`: follows the run state of every session the page attaches, and unread marks other tabs set.

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:443-638` · function · ×1 files · ×1 uses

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

**`PiTranscript`** · `src/frontend/features/pi/PiTranscript.tsx:549-770` · function · ×1 files · ×1 uses

```tsx
export function PiTranscript({ transcript, held = [], onRetryHeld, onDeleteHeld, fileLinks, search = null, onBranch, onDeleteTurn, onEditTurn, paddingBottom, onColumnChange, readOnly, revealNoticeRef, charsPerToken }: {
  transcript: Transcript
  /** Sent but unconfirmed messages, shown below the turns. */
  held?: readonly HeldMessage[]
  onRetryHeld?: (id: string) => void
  onDeleteHeld?: (id: string) => void
  fileLinks: FileLinks
  /** The session search hit to show: its turn is mounted and opened, the view scrolls to it and every hit is painted (CSS Custom Highlight API). */
  search?: PiSearchFocus | null
  onBranch?: (entryId: string) => void
  onDeleteTurn?: (entryId: string) => void
  onEditTurn?: (entryId: string, text: string, images: ImageContent[]) => void
  paddingBottom?: number
  onColumnChange?: (column: HTMLDivElement | null) => void
  readOnly?: boolean
  /** Receives the jump to a factory notice's card (by its key), for the tab's waves strip: it reveals the notice's turn, mounted or not. */
  revealNoticeRef?: Ref<NoticeJump | null>
  /** The session model's characters per token, for the token counts of pruned context. */
  charsPerToken?: number
})
```

Every turn as the regular chat's Q&A card in the shared `ConversationColumn` (paging, following the end, open state, width,
wide mode): the question and the answer with the shared turn actions (`TurnQuestion`, `TurnAnswer`), activity folded into
"Process details". File links open through `fileLinks`.

- A turn's key is its prompt's entry id, a pending prompt's its position until its entry arrives
- A search hit (`search`) reveals its turn, scrolls to the hit, centred, and holds the view there; Enter and Shift+Enter
  (outside text fields) step through the session's hits, Escape clears
- `onBranch` adds "Branch session from this point" to settled turns, with the entry id of the turn's last persisted message
- `onDeleteTurn` and `onEditTurn` add delete and edit to the question of each turn with a persisted prompt, compactions
  aside, and to none while a run is live (`TurnEditsPaused`). Both get the prompt's entry id; the transcript follows the host's resync
- A settled turn's props hold through streamed deltas, sends, deletes and tool runs of other turns (`useTurnViews`)
- `onColumnChange` gets the turn column, for the top bar's model name to make way for it like a chat's
- `readOnly` (a session preview): keys never reach its column

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:64-201` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenSession }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenSession: (session: PiSessionInfo, repo: string | null) => void
})
```

Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest coding session ran, hovering it lists its newest sessions beside the list, a click on one opens it
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

**`markPiSessionRead`** · `src/frontend/features/pi/sessionStore.ts:199-203` · function · ×1 files · ×1 uses

```ts
export function markPiSessionRead(sessionId: string): void
```

Clear the unread mark of `sessionId`, e.g. while it is in view.

**`observePiSocket`** · `src/frontend/features/pi/piSocket.ts:139-156` · function · ×1 files · ×1 uses

```ts
export function observePiSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while nothing is attached, so host events keep arriving. Returns the unobserve.

**`orchestratorDetail`** · `src/frontend/features/pi/factoryDetail.ts:36-50` · function · ×1 files · ×1 uses

```ts
export function orchestratorDetail(orchestrator: FactoryOrchestrator): string
```

An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked with its answers.

**`planDetail`** · `src/frontend/features/pi/factoryDetail.ts:128-138` · function · ×1 files · ×1 uses

```ts
export function planDetail(plan: FactoryPlan): string
```

The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification.

**`reviewerDetail`** · `src/frontend/features/pi/factoryDetail.ts:64-73` · function · ×1 files · ×1 uses

```ts
export function reviewerDetail(wave: FactoryWaveDetail): string
```

A wave's reviewer: its task reviews, then its wave reviews, each with findings.

**`scoutDetail`** · `src/frontend/features/pi/factoryDetail.ts:109-118` · function · ×1 files · ×1 uses

```ts
export function scoutDetail({ concern, questions, state, error, report }: FactoryScout): string
```

A scout: its state, concern and questions, then its report once written.

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:47-91` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the run events of the sessions this page attached; returns the stop.

**`transcriptOfEntries`** · `src/frontend/features/pi/transcript.ts:117-119` · function · ×1 files · ×1 uses

```ts
export function transcriptOfEntries(entries: SessionEntries): Transcript
```

A settled transcript of persisted `entries`, as an `attached` snapshot of an idle session would give.

**`usePiRepositories`** · `src/frontend/features/pi/sessionStore.ts:179-181` · function · ×1 files · ×1 uses

```ts
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git` (`/api/pi/repos`), read along with the session lists: empty until a `usePiSessions` read them.

**`usePiSessionStatus`** · `src/frontend/features/pi/sessionStore.ts:253-256` · function · ×1 files · ×1 uses

```ts
export function usePiSessionStatus(sessionId: string | null): PiSessionStatus
```

Live status of `sessionId`, idle and read for null.

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:209-295` · function · ×1 files · ×1 uses

```tsx
export function usePiSidebar({ onOpen, workspaceActions }: {
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
})
```

Sidebar rows for Pi coding sessions, from the app's session store. Workbench `document` chats stay with their file (G5).

- Each mount and each checkout outside the mounts gets a Sessions folder, worktree sessions sit under their main checkout
- Forks nest under their parent, a row shows its worktree, pin, context use, cost and running/waiting/unread dot
- A row opens its session, or switches to the tab already showing it; `+` starts a session in a new tab
- Sessions pin from their row's menu and delete with its trash button
