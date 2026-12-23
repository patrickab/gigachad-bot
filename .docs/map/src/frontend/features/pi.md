# `src/frontend/features/pi`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`AgentLine.tsx`](pi/AgentLine.tsx.md)                               | One-line agent row: role, name, then tier, tokens in/out and cost; the whole row opens the agent window. |
| [`BrainstormCards.tsx`](pi/BrainstormCards.tsx.md)                   | The Brainstorm tab's flat cards (contract brainstorm-overview) and the record pieces its documents… |
| [`BrainstormDiffNotice.tsx`](pi/BrainstormDiffNotice.tsx.md)         | Renders the Pi custom message `brainstorm-diff` (the brainstorm logs the supervisor received at a turn) as a collapsed… |
| [`BrainstormDocument.tsx`](pi/BrainstormDocument.tsx.md)             | One idea's or plan's document in the Brainstorm panel (contract brainstorm-document): a written page in place of the… |
| [`BrowserPanel.tsx`](pi/BrowserPanel.tsx.md)                         | The thread's browser as a pinned tab of the tab's file panel (`PinnedPanel`, a portal), contract session-browser. |
| [`BtwPanel.tsx`](pi/BtwPanel.tsx.md)                                 | The `/btw` side-question panel, drawn as a pinned tab of the tab's file panel (`PinnedPanel`, a portal). |
| [`ContextUsagePopover.tsx`](pi/ContextUsagePopover.tsx.md)           | The top bar's context readout as a trigger, opening what a thread's context is made of (the parts of ./contextUsage). |
| [`DecideInbox.tsx`](pi/DecideInbox.tsx.md)                           | The Factory sidebar's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding… |
| [`DecidedForYou.tsx`](pi/DecidedForYou.tsx.md)                       | The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api, `GET… |
| [`FactoryCard.tsx`](pi/FactoryCard.tsx.md)                           | ? |
| [`FactoryDocs.tsx`](pi/FactoryDocs.tsx.md)                           | The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map… |
| [`FactoryNotices.tsx`](pi/FactoryNotices.tsx.md)                     | The `factory-notice` custom message's renderer: a notice with a card shows as a factory event (./factoryView), others… |
| [`FactoryRelease.tsx`](pi/FactoryRelease.tsx.md)                     | The Factory sidebar's release indicator: whether the running factory is behind its repository's master, and promoting… |
| [`FactorySidebar.tsx`](pi/FactorySidebar.tsx.md)                     | The factory panel of a factory session (a Pi session or an agent thread, ./useThreadFactory), the first pinned tab of… |
| [`FactoryTool.tsx`](pi/FactoryTool.tsx.md)                           | A `factory` tool call in a Pi transcript: its verb and params, then its result as a card, a rendered answer or text. |
| [`FoldedContext.tsx`](pi/FoldedContext.tsx.md)                       | Folded context: ranges of the conversation a harness folded out of what the model sees, from the neutral… |
| [`InjectedContext.tsx`](pi/InjectedContext.tsx.md)                   | The row of a `contextInjected` thread item (contract engine-choice, "A background process that ended"): one thin line… |
| [`InsightBlockers.tsx`](pi/InsightBlockers.tsx.md)                   | What blocks the factory, for the Analytics tab: failed calls, waiting share per role and the error log (contract… |
| [`InsightCharts.tsx`](pi/InsightCharts.tsx.md)                       | Graphical charts for the Factory sidebar's Analytics tab: horizontal bars, bars switchable to box plots, stacked bars… |
| [`InsightContext.tsx`](pi/InsightContext.tsx.md)                     | The Analytics tab's context views (contract insights-metrics-ui): whether a role's context can be cache-optimised. |
| [`InsightRuntime.tsx`](pi/InsightRuntime.tsx.md)                     | The Analytics tab's runtime views (contract insights-metrics-ui): where a scope's wall time went, and how parallel it… |
| [`InsightSpecifications.tsx`](pi/InsightSpecifications.tsx.md)       | The Analytics tab's specifications table (contract insights-metrics-ui): each specification's inputs beside its outcome. |
| [`InsightSwimlanes.tsx`](pi/InsightSwimlanes.tsx.md)                 | Swimlanes of one wave's agents on a shared time axis, grouped by role, for the Analytics tab's "Where the time went". |
| [`LegacySessionTab.tsx`](pi/LegacySessionTab.tsx.md)                 | Tab view for a Pi tab naming a pre-thread Pi session: opens its listed thread or shows a read-only transcript. |
| [`MemoryTool.tsx`](pi/MemoryTool.tsx.md)                             | ? |
| [`PiComposer.tsx`](pi/PiComposer.tsx.md)                             | The Pi tab's composer: `ChatInput` wired to a Pi session (prompts, `!` commands, steering and follow-ups, dialogs,… |
| [`PiSearchBar.tsx`](pi/PiSearchBar.tsx.md)                           | The search hit bar at a thread transcript's top edge: the shown hit's position, previous, next and clear. |
| [`PiSessionPicker.tsx`](pi/PiSessionPicker.tsx.md)                   | The Alt+A panel over every Pi coding session: the user's threads (`features/threads/threadSessions`). |
| [`PiTab.tsx`](pi/PiTab.tsx.md)                                       | The Pi tab: shows one agent thread in tab layout, the new-thread launcher, or a placeholder for a pre-thread Pi session. |
| [`PiTopBar.tsx`](pi/PiTopBar.tsx.md)                                 | The Pi tab's top bar pills and composer readouts for model, thinking, context, cost and cache share, plus the panel bar. |
| [`PiWorkspacePicker.tsx`](pi/PiWorkspacePicker.tsx.md)               | The project dropdown of an empty chat's composer: picks the folder the first message starts a Pi thread in, and lists… |
| [`PlanTree.tsx`](pi/PlanTree.tsx.md)                                 | A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and… |
| [`PreviewAppView.tsx`](pi/PreviewAppView.tsx.md)                     | A thread workspace's preview opened as the app (contract thread-workspaces): the preview fills the whole window above… |
| [`PrunedContext.tsx`](pi/PrunedContext.tsx.md)                       | Pruned context: tool calls a harness took out of what the model sees, from the neutral `contextPruned` thread items (a… |
| [`RepoWiki.tsx`](pi/RepoWiki.tsx.md)                                 | The wiki view of a repository's `.docs` (./repoWiki): opened from the repo label in a Pi composer (./PiTopBar), shown… |
| [`SessionCard.tsx`](pi/SessionCard.tsx.md)                           | A session as the Alt+A panel (`PiSessionPicker`) and the sidebar's inbox (`SessionInbox`) show it. |
| [`SessionInbox.tsx`](pi/SessionInbox.tsx.md)                         | The sidebar's inbox: the sessions of the last hour and those waiting for the user, as the cards the Alt+A panel shows,… |
| [`ShellNotices.tsx`](pi/ShellNotices.tsx.md)                         | Renders pi-interactive-shell's background-session notices in the transcript and tells which ones stay out of it. |
| [`ShellOutput.tsx`](pi/ShellOutput.tsx.md)                           | A thread's `!`/`!!` run in the transcript (contract pi-tab-threads, "Shell commands"), as the Pi tab showed Pi's `!`… |
| [`SubagentMessages.tsx`](pi/SubagentMessages.tsx.md)                 | Renderers of the subagent extension's custom messages (`intercom_message`, `subagent-notify`) as folded cards.… |
| [`SubagentRoster.tsx`](pi/SubagentRoster.tsx.md)                     | The subagent roster above the Pi composer and its roster state (rows, dismissals, the clearing a new run does). |
| [`ThreadPreviewPanel.tsx`](pi/ThreadPreviewPanel.tsx.md)             | A thread workspace's live preview as the `Preview` pinned tab of the tab's file panel (`PinnedPanel`, a portal),… |
| [`ThreadTranscript.tsx`](pi/ThreadTranscript.tsx.md)                 | The one rendering of a thread's items (contract thread-view): turn cards, tool rows and the Pi item renderers. Used by… |
| [`ThreadView.tsx`](pi/ThreadView.tsx.md)                             | One agent thread's view (docked in a side panel or filling a Pi tab): header, transcript and composer on any harness. |
| [`ThreadWidgets.tsx`](pi/ThreadWidgets.tsx.md)                       | What a thread's agent shows the user, each a row in the transcript and a tab of the file panel: widgets (tool… |
| [`ThreadWorkspaceControls.tsx`](pi/ThreadWorkspaceControls.tsx.md)   | A thread's workspace in the Pi tab's composer row, after the repo label (contract thread-workspaces): a branch icon… |
| [`VideoPreview.tsx`](pi/VideoPreview.tsx.md)                         | ? |
| [`WaveAnalytics.tsx`](pi/WaveAnalytics.tsx.md)                       | The Factory sidebar's Analytics tab: the factory's `insights` answer for all waves or one. |
| [`agentWindow.ts`](pi/agentWindow.ts.md)                             | Opens an agent's floating window by its factory handle (`coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ...). |
| [`brainstormDocument.ts`](pi/brainstormDocument.ts.md)               | The Brainstorm panel's documents (contract brainstorm-document): one idea's or plan's page, derived from the sections… |
| [`brainstormOverview.ts`](pi/brainstormOverview.ts.md)               | The Brainstorm tab's flat model (contract brainstorm-overview): every idea and plan once, as a card in one of the… |
| [`btw.ts`](pi/btw.ts.md)                                             | The `/btw` side questions of an agent thread shown by `BtwPanel` (`useThreadSideQuestion`). |
| [`composerInput.ts`](pi/composerInput.ts.md)                         | What a Pi composer send means (prompt, `!` command, `/compact`) and the composer's `/` and `@` suggestions, plus the… |
| [`contextUsage.ts`](pi/contextUsage.ts.md)                           | What a thread's context is made of, as the top bar's context popover shows it: the parts of the harness-neutral… |
| [`decideInbox.ts`](pi/decideInbox.ts.md)                             | The Factory sidebar's Decide inbox model: every item that needs the owner, each once. Pure, no React; DecideInbox.tsx… |
| [`factoryCard.ts`](pi/factoryCard.ts.md)                             | The factory's card (contract `cards`, version 1): the readable form of a factory notice or `factory` tool result,… |
| [`factoryDetail.ts`](pi/factoryDetail.ts.md)                         | Pure markdown builders for the factory's agent windows (features/factory AgentWindow): an orchestrator's contracts,… |
| [`factoryView.tsx`](pi/factoryView.tsx.md)                           | The Pi tab's factory view switch and the factory event cards and notices of a transcript. |
| [`fastLaneCards.ts`](pi/fastLaneCards.ts.md)                         | The Plans tab's cards of fast-lane tasks: tasks started outside a plan's wave (`tasks.start`), from the parsed… |
| [`mapAgentView.ts`](pi/mapAgentView.ts.md)                           | What an agent loads of a repository's map (`map.agentView`), read for the Factory sidebar's Docs tab… |
| [`notifications.ts`](pi/notifications.ts.md)                         | System notifications for agent thread runs, started once by `AppShell` (port of omp-web's notification rules, MIT,… |
| [`openFile.tsx`](pi/openFile.tsx.md)                                 | Pi's `/files` in a thread (`pi-extensions/files.ts`): its `open-file` custom message, a `custom/open-file` harness item… |
| [`planTree.ts`](pi/planTree.ts.md)                                   | A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model). |
| [`renderers.ts`](pi/renderers.ts.md)                                 | Registers Pi custom-message renderers as thread item renderers and re-exports the shared tool renderer registry. |
| [`repoWiki.ts`](pi/repoWiki.ts.md)                                   | The human pages of a repository's `.docs` folder for the wiki view (./RepoWiki.tsx), read from the mounted file tree. |
| [`searchFocus.ts`](pi/searchFocus.ts.md)                             | The search hit a thread transcript is showing: the session picker sets it, the transcript scrolls to and paints it,… |
| [`sortedByValue.ts`](pi/sortedByValue.ts.md)                         | Stable sort of rows by one sortable value with nulls last, shared by the factory sidebar's tables. |
| [`subagents.ts`](pi/subagents.ts.md)                                 | The subagent roster's data over a thread's items (contract thread-view, "Subagents"), folded into one row per child. |
| [`types.ts`](pi/types.ts.md)                                         | Pi shapes the Pi tab reads: custom messages, commands, models and extension dialogs, plus re-exported tool call types. |
| [`useBrainstorm.ts`](pi/useBrainstorm.ts.md)                         | The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.… |
| [`useFastLaneTasks.ts`](pi/useFastLaneTasks.ts.md)                   | The fast-lane cards of a repo for the Plans tab: the core's `tasks.list` as the parsed tasks, provides… |
| [`usePiSidebar.tsx`](pi/usePiSidebar.tsx.md)                         | Resolves each Pi session to its checkout; builds the sidebar Sessions folders the pickers share. |
| [`useSessionWaves.ts`](pi/useSessionWaves.ts.md)                     | The data of a factory session's panel (a Pi session or an agent thread, by its id as the factory's origin). Consumes… |
| [`useSkillCommands.ts`](pi/useSkillCommands.ts.md)                   | The user's skill library as the composer's `/skill:&lt;name>` commands, next to what the session itself offers. The… |
| [`useThreadBrowser.tsx`](pi/useThreadBrowser.tsx.md)                 | A thread's browser in the Pi tab (contract session-browser, "Frontend panel"): the `Browser` pinned tab of the file… |
| [`useThreadContextBreakdown.ts`](pi/useThreadContextBreakdown.ts.md) | The context breakdown of one thread, for the top bar's context popover (contract thread-features-seams). |
| [`useThreadFactory.tsx`](pi/useThreadFactory.tsx.md)                 | The factory part of a Pi tab's thread (contract thread-tab-parts): the Factory panel for `ThreadView`'s `aside` and the… |
| [`useThreadPreview.tsx`](pi/useThreadPreview.tsx.md)                 | A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel and "open as app". |
| [`useThreadRoster.tsx`](pi/useThreadRoster.tsx.md)                   | The Pi tab's subagent roster on a thread (contracts thread-tab-parts, pi-tab-threads): rows of `useThreadSubagents.ts`,… |
| [`useThreadSideQuestion.tsx`](pi/useThreadSideQuestion.tsx.md)       | `/btw` side questions on an agent thread (contracts pi-tab-threads, thread-tab-parts), shown in `BtwTab` as on a Pi… |
| [`useThreadSubagents.ts`](pi/useThreadSubagents.ts.md)               | The subagent roster's rows for one thread (contract thread-view, "Subagents"): `rowsFromThreadItems` of `subagents.ts`… |
| [`useThreadTurnActions.ts`](pi/useThreadTurnActions.ts.md)           | Fork, edit and delete actions of a Pi-tab thread's turns, gated by the thread's harness capabilities. |
| [`useThreadWorkspace.tsx`](pi/useThreadWorkspace.tsx.md)             | A thread's workspace in the Pi tab (contract thread-workspaces): its controls in the composer row and its `Diff` pinned… |
| [`waveAnalytics.ts`](pi/waveAnalytics.ts.md)                         | Wave analytics table model (no React): the columns of a `waves.table` answer, their cell texts and the row sort. |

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
- [`src/frontend/features/editor/diff/`](editor/diff.md)
- [`src/frontend/features/settings/`](settings.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiInsertion`](pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×4 | ×5 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:85-90` |
| [`PiCatalogProps`](pi/PiTopBar.tsx.md#interface-PiCatalogProps) | type | ×3 | ×3 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:57` |
| [`PiLaunch`](pi/PiTab.tsx.md#interface-PiLaunch) | interface | ×2 | ×2 | First message of a Pi tab started from a chat, sent once the tab's thread exists. | `src/frontend/features/pi/PiTab.tsx:55-64` |
| [`Transcript`](../lib/client/state/threadTypes.ts.md#interface-Transcript) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/features/pi/ThreadTranscript.tsx:65` |
| [`usePiRepositories`](pi/usePiSidebar.tsx.md#interface-usePiRepositories) | function | ×2 | ×2 | The checkouts under `~/git` (`/api/pi/repos`), empty until read. | `src/frontend/features/pi/usePiSidebar.tsx:31-33` |
| [`AgentWindowContext`](pi/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/agentWindow.ts:10` |
| [`FactoryScout`](pi/factoryDetail.ts.md#interface-FactoryScout) | interface | ×1 | ×1 | The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types. | `src/frontend/features/pi/factoryDetail.ts:12-21` |
| [`LaunchHarness`](pi/PiTab.tsx.md#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:67-74` |
| [`PiPanelBar`](pi/PiTopBar.tsx.md#interface-PiPanelBar) | function | ×1 | ×1 | The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar:… | `src/frontend/features/pi/PiTopBar.tsx:381-394` |
| [`PiSessionPicker`](pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:143-268` |
| [`PiTab`](pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×1 | A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a… | `src/frontend/features/pi/PiTab.tsx:137-176` |
| [`PiThinkingSelector`](pi/PiTopBar.tsx.md#interface-PiThinkingSelector) | function | ×1 | ×1 | The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model… | `src/frontend/features/pi/PiTopBar.tsx:87-90` |
| [`PiWorkspacePicker`](pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:70-206` |
| [`SessionInbox`](pi/SessionInbox.tsx.md#interface-SessionInbox) | function | ×1 | ×1 | Lists the sessions waiting for the user or changed within `INBOX_AGE_MS`, none archived, newest first; nothing without… | `src/frontend/features/pi/SessionInbox.tsx:18-64` |
| [`ThreadHeaderProps`](pi/ThreadView.tsx.md#interface-ThreadHeaderProps) | type | ×1 | ×1 | What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read. | `src/frontend/features/pi/ThreadView.tsx:53` |
| [`ThreadTranscript`](pi/ThreadTranscript.tsx.md#interface-ThreadTranscript) | function | ×1 | ×1 | A transcript as turn cards; the last turn is live while the thread runs or streams. | `src/frontend/features/pi/ThreadTranscript.tsx:541-594` |
| [`ThreadView`](pi/ThreadView.tsx.md#interface-ThreadView) | function | ×1 | ×1 | One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests. | `src/frontend/features/pi/ThreadView.tsx:279-494` |
| [`legacySessionItem`](pi/LegacySessionTab.tsx.md#interface-legacySessionItem) | function | ×1 | ×1 | The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`. | `src/frontend/features/pi/LegacySessionTab.tsx:27-29` |
| [`orchestratorDetail`](pi/factoryDetail.ts.md#interface-orchestratorDetail) | function | ×1 | ×1 | An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked… | `src/frontend/features/pi/factoryDetail.ts:36-50` |
| [`piSessionFolder`](pi/usePiSidebar.tsx.md#interface-piSessionFolder) | function | ×1 | ×1 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/pi/usePiSidebar.tsx:66-69` |
| [`piSessionRepository`](pi/usePiSidebar.tsx.md#interface-piSessionRepository) | function | ×1 | ×1 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/pi/usePiSidebar.tsx:41-49` |
| [`piSessionTabItem`](pi/LegacySessionTab.tsx.md#interface-piSessionTabItem) | function | ×1 | ×1 | The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript… | `src/frontend/features/pi/LegacySessionTab.tsx:32-35` |
| [`planDetail`](pi/factoryDetail.ts.md#interface-planDetail) | function | ×1 | ×1 | The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification. | `src/frontend/features/pi/factoryDetail.ts:128-138` |
| [`reviewerDetail`](pi/factoryDetail.ts.md#interface-reviewerDetail) | function | ×1 | ×1 | A wave's reviewer: its task reviews, then its wave reviews, each with findings. | `src/frontend/features/pi/factoryDetail.ts:64-73` |
| [`scoutDetail`](pi/factoryDetail.ts.md#interface-scoutDetail) | function | ×1 | ×1 | A scout: its state, concern and questions, then its report once written. | `src/frontend/features/pi/factoryDetail.ts:109-118` |
| [`startPiNotifications`](pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:70-113` |
| [`useHarnessModelPicking`](pi/PiTopBar.tsx.md#interface-useHarnessModelPicking) | function | ×1 | ×1 | What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a… | `src/frontend/features/pi/PiTopBar.tsx:163-186` |
| [`useLaunchHarness`](pi/PiTab.tsx.md#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, picked in the model dropdown's Manage models. | `src/frontend/features/pi/PiTab.tsx:85-104` |
| [`usePiSidebar`](pi/usePiSidebar.tsx.md#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:136-221` |
| [`usePiThreadUnread`](pi/usePiSidebar.tsx.md#interface-usePiThreadUnread) | function | ×1 | ×1 | Whether thread `threadId` changed since the user last read it; false for null. | `src/frontend/features/pi/usePiSidebar.tsx:110-112` |
| [`useSkillCommands`](pi/useSkillCommands.ts.md#interface-useSkillCommands) | function | ×1 | ×1 | What `/` and `@` offer in a composer: `sessionCommands` (null before a session exists: no builtins either) with the… | `src/frontend/features/pi/useSkillCommands.ts:23-30` |

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:85-90` · interface · ×4 files · ×5 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:57` · type · ×3 files · ×3 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

**`PiLaunch`** · `src/frontend/features/pi/PiTab.tsx:55-64` · interface · ×2 files · ×2 uses

```tsx
export interface PiLaunch
```

First message of a Pi tab started from a chat, sent once the tab's thread exists.

**`Transcript`** · `src/frontend/features/pi/ThreadTranscript.tsx:65` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](../lib/client/state/threadTypes.ts.md#interface-Transcript)

**`usePiRepositories`** · `src/frontend/features/pi/usePiSidebar.tsx:31-33` · function · ×2 files · ×2 uses

```tsx
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read.

**`AgentWindowContext`** · `src/frontend/features/pi/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`FactoryScout`** · `src/frontend/features/pi/factoryDetail.ts:12-21` · interface · ×1 files · ×1 uses

```ts
export interface FactoryScout
```

The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types.

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:67-74` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:381-394` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar: live dot, harness
(a thread's, when it has a choice), thinking, model, then the context readout and `actions`.

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:143-268` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
- A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
- Picking a session opens it, or switches to the tab already showing it
- Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
- The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:137-176` · function · ×1 files · ×1 uses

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

A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.

- A tab with a thread shows it (`ThreadTab`); one still naming a Pi session from before agent threads shows `LegacySessionTab`
- A tab without either is the new-thread launcher (`NewThreadTab`); its first send creates the thread, reports it through
  `onViewChange` and is sent once the thread is read
- `launch` (a chat's first message) starts a thread like a send; its card shows until the thread holds the prompt, then `onLaunched`

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:87-90` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model pills beside it.
Nothing for a model without reasoning (`["off"]`).

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:70-206` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenThread }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

Dropdown that picks the directory a chat's first message starts a Pi session in, `None` keeps a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest session ran, hovering it lists its newest sessions beside the list, a click on one opens its thread (importing a file first)
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:18-64` · function · ×1 files · ×1 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void })
```

Lists the sessions waiting for the user or changed within `INBOX_AGE_MS`, none archived, newest first; nothing without one.

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:53` · type · ×1 files · ×1 uses

```tsx
export type ThreadHeaderProps
```

What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read.

**`ThreadTranscript`** · `src/frontend/features/pi/ThreadTranscript.tsx:541-594` · function · ×1 files · ×1 uses

```tsx
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  /** Receives the turn column, which a top bar's model name makes way for. */
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** A live thread's view (not a read-only session file): only then does Alt+V switch the tab's factory events. */
  interactive?: boolean
})
```

A transcript as turn cards; the last turn is live while the thread runs or streams.

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:279-494` · function · ×1 files · ×1 uses

```tsx
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, composerTrailing, insertion, onInserted, lead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, pendingPrompt = null, onPromptShown, onShell, onSideQuestion, followUps, turnActions, search,
  contextBreakdown, composerRoster, aside,
}: ThreadViewProps)
```

One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests.

- `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
- `lead` leads the next prompt once (a PDF chat's `Text: <path>`, a moved file's new path), `onLeadSent` follows. Commands never carry it
- A refused or failed send keeps the draft and shows why with the composer's notices

**`legacySessionItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem
```

The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`.

**`orchestratorDetail`** · `src/frontend/features/pi/factoryDetail.ts:36-50` · function · ×1 files · ×1 uses

```ts
export function orchestratorDetail(orchestrator: FactoryOrchestrator): string
```

An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked with its answers.

**`piSessionFolder`** · `src/frontend/features/pi/usePiSidebar.tsx:66-69` · function · ×1 files · ×1 uses

```tsx
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

**`piSessionRepository`** · `src/frontend/features/pi/usePiSidebar.tsx:41-49` · function · ×1 files · ×1 uses

```tsx
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

**`piSessionTabItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:32-35` · function · ×1 files · ×1 uses

```tsx
export async function piSessionTabItem(sessionId: string, repo: string, projectSlug: string | null): Promise<WorkspaceItem>
```

The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript (`LegacySessionTab`).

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

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:70-113` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:163-186` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a proprietary
harness, its own Manage models. Null without controls, and without models unless the harness can still be switched away.

A hook, not a component, so a bar that swaps between a chat's model and a harness's keeps one dropdown, open across the switch.

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:85-104` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, picked in the model dropdown's Manage models.

The pick is the user's `launch_model` setting: every launcher on every device shares it, and it stays until another harness is picked. Pi is the default.
A kept harness the engine no longer offers falls back to Pi; a kept Claude harness choice starts on Pi's listed `anthropic/<slug>`
(`choiceOnServedHarness`), the setting itself stays until the user picks.

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:136-221` · function · ×1 files · ×1 uses

```tsx
export function usePiSidebar({ onOpen, workspaceActions }: {
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
})
```

Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5).

- Each mount and each checkout outside the mounts gets a Sessions folder, worktree sessions sit under their main checkout
- Forks nest under their parent, a row shows its worktree, pin and running/waiting/unread dot
- A row opens its thread (a file's row imports it first), or switches to the tab already showing it; `+` starts a thread in a new tab
- Sessions pin from their row's menu and delete with its trash button

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:110-112` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

Whether thread `threadId` changed since the user last read it; false for null.

**`useSkillCommands`** · `src/frontend/features/pi/useSkillCommands.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function useSkillCommands(sessionCommands: readonly PiCommand[] | null, files: readonly string[], enabled = true): ComposerCommands
```

What `/` and `@` offer in a composer: `sessionCommands` (null before a session exists: no builtins either) with the skill library, and `files`. Without a library until it is read, or when that fails.
