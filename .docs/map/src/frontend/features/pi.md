# `src/frontend/features/pi`

The coding-agent tab: shows and steers an agent's conversation, with panels for factory work, browser and preview.

Here a person starts a coding agent in a repository, follows its conversation, answers its questions and reviews its changes. Despite the name it serves every harness (the program that runs a model as an agent), not only Pi. It also holds the panel through which the owner follows and steers the agent factory, which runs coding agents in the background, and the session lists of the sidebar and the Alt+A picker.

The first message in an empty tab creates a thread, an agent conversation kept by the agent engine behind the backend; `PiTab.tsx` keeps that message until `ThreadView.tsx` has loaded the thread and sends it. `composerInput.ts` tells shell runs and `/compact` from prompts, and `ThreadView.tsx` sends them on, picking commands and side questions out of the prompts, while `ThreadTranscript.tsx` groups the thread's live items into turns and draws special items through renderers that register themselves on import; while a thread runs in a tab that is not shown, the drawn transcript stands still. `PiTab.tsx` adds the factory panel, browser, preview, workspace diff and the repository's findings through a hook each, and the agent's widgets through the wrapper component of `ThreadWidgets.tsx`. The factory panel turns the factory's answers into cards and the per-agent wave table in pure model files, while the other Analytics charts and tables are mapped in their view files; its plans, tasks and waves keep their last good answer when a read fails. The agent engine keeps the conversations and the factory its own records, both read through the backend; drafts, some view choices and a small cache of factory answers stay in the browser.

## Boundaries

- Must not import `src/frontend/features/factory`, which imports this directory; agent windows are opened through the context in `agentWindow.ts`, and views must work when no window host exists
- Used by the app shell and by the factory, navigation, workbench and mobile features; the phone shares the reading of a thread's factory work, its preview and the model naming, and draws its own screens
- The context breakdown and editing a prompt depend on the harness's reported capabilities, not on its name; shell runs, side questions and `/compact` are not gated by harness; Pi by name matters for the renderers of its extensions' messages, for old Pi sessions and as the launcher's fallback harness
- A factory figure that is unknown (null) must read as unknown or be left out, never as 0
- Components that hold the top bar or composer must not render from the live transcript: a streamed piece of text re-renders what reads the whole transcript, a new or changed item (also a tool's live output) what reads its items
- Code that needs a thread's current items reads the live thread's store, not the drawn transcript, which lags behind in a hidden tab

## Where to change

- Give a tool call or a stored Pi extension message its own look in the transcript (register a renderer and import it in the transcript): `src/frontend/features/pi/ThreadTranscript.tsx`, `src/frontend/features/pi/renderers.ts`
- Add a panel or feature to the agent tab (a hook of its own, joined in the tab): `src/frontend/features/pi/PiTab.tsx`, `src/frontend/features/pi/useThreadPreview.tsx`
- Change which status section an idea or plan falls into, or what counts as waiting for the owner: `src/frontend/features/pi/brainstormOverview.ts`, `src/frontend/features/pi/decideInbox.ts`
- Add a section to the full page of an idea or plan (needs a heading in the model and content in the view): `src/frontend/features/pi/BrainstormDocument.tsx`, `src/frontend/features/pi/brainstormDocument.ts`
- Add a `/` command or change how typed input is interpreted: `src/frontend/features/pi/ThreadView.tsx`, `src/frontend/features/pi/composerInput.ts`
- Change which repository or worktree a session is listed under: `src/frontend/features/pi/usePiSidebar.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`planGraph/`](pi/planGraph.md)                                      | The graph of the agent factory's plans, waves and tasks: what it shows, how it connects, the selected card's details. |
| [`AgentLine.tsx`](pi/AgentLine.tsx.md)                               | One-line row for a factory agent (role, name, tier, tokens, cost) that opens the agent's window on click. |
| [`BrainstormCards.tsx`](pi/BrainstormCards.tsx.md)                   | Cards for brainstorm ideas, plans and fast-lane tasks, plus the editable record pieces that documents and inbox reuse. |
| [`BrainstormDiffNotice.tsx`](pi/BrainstormDiffNotice.tsx.md)         | Shows in the transcript which brainstorm changes the supervisor agent received at a turn, as a collapsed card. |
| [`BrainstormDocument.tsx`](pi/BrainstormDocument.tsx.md)             | Full page for one brainstorm idea or plan, shown in the factory panel in place of the card list. |
| [`BrowserPanel.tsx`](pi/BrowserPanel.tsx.md)                         | File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input. |
| [`BtwPanel.tsx`](pi/BtwPanel.tsx.md)                                 | File panel tab for `/btw` side questions: the current question with its answer and follow-ups, earlier ones collapsed. |
| [`ContextUsagePopover.tsx`](pi/ContextUsagePopover.tsx.md)           | Popover on the top bar's context readout that breaks down what fills a thread's context window. |
| [`DecideInbox.tsx`](pi/DecideInbox.tsx.md)                           | Inbox in the factory panel of what waits on the owner; a row expands to its answer control or a link to the plan. |
| [`DecidedForYou.tsx`](pi/DecidedForYou.tsx.md)                       | List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction. |
| [`FactoryCard.tsx`](pi/FactoryCard.tsx.md)                           | Draws a factory card, the collapsible event the agent factory posts into a transcript about a task, wave or plan. |
| [`FactoryDocs.tsx`](pi/FactoryDocs.tsx.md)                           | Docs tab of the factory panel: which parts of the repository map an agent role loads, or the map's own explorer page. |
| [`FactoryNotices.tsx`](pi/FactoryNotices.tsx.md)                     | Shows the agent factory's notices in a session's transcript, as a factory event card or as plain text. |
| [`FactoryRelease.tsx`](pi/FactoryRelease.tsx.md)                     | Indicator in the factory panel that the running factory is behind its master branch, with a button to promote it. |
| [`FactorySidebar.tsx`](pi/FactorySidebar.tsx.md)                     | The factory panel beside a session: tabs for its plans, wave analytics and the docs its agents load. |
| [`FactoryTool.tsx`](pi/FactoryTool.tsx.md)                           | Shows an agent's calls to the agent factory in the transcript, and supplies the collapsible row other tools reuse |
| [`FoldedContext.tsx`](pi/FoldedContext.tsx.md)                       | Works out which conversation turns an agent folded out of its context and draws the row that stands in for them |
| [`HostPicker.tsx`](pi/HostPicker.tsx.md)                             | The host button (a computer icon) of a new session's composer: every host of the network (`/api/machines/hosts`), this… |
| [`InjectedContext.tsx`](pi/InjectedContext.tsx.md)                   | Draws the thin transcript line for text the system put into an agent's context, such as an ended background process |
| [`InsightBlockers.tsx`](pi/InsightBlockers.tsx.md)                   | Analytics views of what holds the agent factory up: failed tool calls, waiting time per role and the error log |
| [`InsightCharts.tsx`](pi/InsightCharts.tsx.md)                       | Small hand-drawn chart kit for the factory's Analytics tab: bars, box plots, stacked bars and trends |
| [`InsightContext.tsx`](pi/InsightContext.tsx.md)                     | Analytics views of what fills each agent role's context and what orchestrating the work costs |
| [`InsightRuntime.tsx`](pi/InsightRuntime.tsx.md)                     | Analytics views of where the factory's running time went and how many agents worked in parallel |
| [`InsightSpecifications.tsx`](pi/InsightSpecifications.tsx.md)       | Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took |
| [`InsightSummary.tsx`](pi/InsightSummary.tsx.md)                     | The top of the Factory sidebar's Analytics tab: the answer's `summary` of the recent waves against those before. |
| [`InsightSwimlanes.tsx`](pi/InsightSwimlanes.tsx.md)                 | Timeline of one wave's agents: one bar per agent on a shared time axis, grouped by role |
| [`LegacySessionTab.tsx`](pi/LegacySessionTab.tsx.md)                 | Opens tabs that still point to an old Pi session: moves them to the matching thread or shows a read-only transcript |
| [`MemoryTool.tsx`](pi/MemoryTool.tsx.md)                             | Shows an agent's reads and changes of its long-term memory as readable rows in the transcript |
| [`PiComposer.tsx`](pi/PiComposer.tsx.md)                             | The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions. |
| [`PiSearchBar.tsx`](pi/PiSearchBar.tsx.md)                           | Small bar above a thread's transcript for stepping through search hits and clearing the search |
| [`PiSessionPicker.tsx`](pi/PiSessionPicker.tsx.md)                   | The Alt+A panel to find, preview, open, archive and delete the user's coding-agent sessions |
| [`PiTab.tsx`](pi/PiTab.tsx.md)                                       | The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one |
| [`PiTopBar.tsx`](pi/PiTopBar.tsx.md)                                 | Header controls of an agent thread: harness, model and thinking pickers, context use, cost and running agents |
| [`PiWorkspacePicker.tsx`](pi/PiWorkspacePicker.tsx.md)               | Project dropdown of an empty chat's composer: picks the folder in which the first message starts an agent thread. |
| [`PlanTree.tsx`](pi/PlanTree.tsx.md)                                 | Draws a factory plan's card as a tree of branches, tasks and agents with their status, token use and timeline bars. |
| [`PreviewAppView.tsx`](pi/PreviewAppView.tsx.md)                     | Full-window view of a thread workspace's live preview, with a slim bar that leads back to gigachad. |
| [`PreviewBody.tsx`](pi/PreviewBody.tsx.md)                           | The body of a thread workspace's preview (contract thread-workspaces), for the desktop's panel and whole-window view… |
| [`PrunedContext.tsx`](pi/PrunedContext.tsx.md)                       | Shows which tool calls were pruned from the model's context and lets the user bring them back into view. |
| [`RepoWiki.tsx`](pi/RepoWiki.tsx.md)                                 | Wiki view of a repository's .docs folder: a page tree beside the selected page rendered as markdown. |
| [`SessionInbox.tsx`](pi/SessionInbox.tsx.md)                         | The sidebar's inbox: sessions waiting for the user or changed within the last hour, each with an archive button. |
| [`ShellNotices.tsx`](pi/ShellNotices.tsx.md)                         | Shows the end of an agent's background shell session as one line in the transcript, and hides successful ones. |
| [`ShellOutput.tsx`](pi/ShellOutput.tsx.md)                           | Shows a shell command the user ran from the composer with ! or !! in the transcript, with its output. |
| [`SubagentMessages.tsx`](pi/SubagentMessages.tsx.md)                 | Shows messages from subagents and other sessions in the transcript as folded one-line cards. |
| [`SubagentRoster.tsx`](pi/SubagentRoster.tsx.md)                     | List of a thread's subagents above the composer: what each is doing, its cost and time, and its output on demand. |
| [`ThreadPreviewPanel.tsx`](pi/ThreadPreviewPanel.tsx.md)             | The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running. |
| [`ThreadTranscript.tsx`](pi/ThreadTranscript.tsx.md)                 | Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness. |
| [`ThreadView.tsx`](pi/ThreadView.tsx.md)                             | The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel. |
| [`ThreadWidgets.tsx`](pi/ThreadWidgets.tsx.md)                       | Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel. |
| [`ThreadWorkspaceControls.tsx`](pi/ThreadWorkspaceControls.tsx.md)   | Branch button in a thread's composer row: shows where the session is, its workspace's state and review, merge, rename. |
| [`VideoPreview.tsx`](pi/VideoPreview.tsx.md)                         | Shows the video frames a model was given for a pasted video, with their times and the file's metadata |
| [`WaveAnalytics.tsx`](pi/WaveAnalytics.tsx.md)                       | Analytics tab of the Factory sidebar: where the factory's money and time went, for all waves or a single one |
| [`agentWindow.ts`](pi/agentWindow.ts.md)                             | Lets any view open a factory agent's floating window by the agent's handle, through a React context |
| [`brainstormDocument.ts`](pi/brainstormDocument.ts.md)               | Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists |
| [`brainstormOverview.ts`](pi/brainstormOverview.ts.md)               | Turns a repository's brainstorm records into the idea and plan cards of the Plans tab, sorted into status sections |
| [`btw.ts`](pi/btw.ts.md)                                             | Rules of `/btw` side questions: recognises the command and rebuilds questions and answers from a hidden forked thread |
| [`composerInput.ts`](pi/composerInput.ts.md)                         | Decides what a message typed to a Pi agent means and suggests `/` commands and `@` files while typing |
| [`contextUsage.ts`](pi/contextUsage.ts.md)                           | Computes what fills an agent thread's context window: labelled parts, their details and the shares of the usage bar |
| [`decideInbox.ts`](pi/decideInbox.ts.md)                             | Collects everything waiting for the owner's decision into one ordered inbox for the Factory sidebar |
| [`factoryCard.ts`](pi/factoryCard.ts.md)                             | Reads and checks the event cards the agent factory attaches to its notices, and derives what their view needs |
| [`factoryDetail.ts`](pi/factoryDetail.ts.md)                         | Writes the markdown shown in the factory's agent windows: orchestrators, reviewers, plans and scouts |
| [`factoryTab.ts`](pi/factoryTab.ts.md)                               | The factory panel's tab id, shared by the panel (./FactorySidebar) and its launcher (./useThreadFactory). On its own… |
| [`factoryView.tsx`](pi/factoryView.tsx.md)                           | Shows factory events in a chat transcript as cards or as the agent's raw text, with a switch per tab and per card |
| [`fastLaneCards.ts`](pi/fastLaneCards.ts.md)                         | Builds the Plans tab's cards for single factory tasks started outside a plan, as building or landed |
| [`mapAgentView.ts`](pi/mapAgentView.ts.md)                           | Loads what an agent role is given of a repository's map and arranges it as a directory tree with token counts |
| [`notifications.ts`](pi/notifications.ts.md)                         | Raises desktop notifications when an agent thread finishes, fails or waits for the user's answer |
| [`openFile.tsx`](pi/openFile.tsx.md)                                 | Opens the file an agent thread's `/files` command picked in the tab's file panel, and shows it as a transcript row |
| [`piModels.ts`](pi/piModels.ts.md)                                   | How a harness model, Pi's own model naming and the catalog's selectors name the same model. No UI: the phone uses it… |
| [`planTree.ts`](pi/planTree.ts.md)                                   | Builds a plan card's tree of specifications, tasks and agents with their status, timing, tokens and cost |
| [`renderers.ts`](pi/renderers.ts.md)                                 | Lets a feature register its own card for a Pi extension's custom messages or for a tool call in the transcript. |
| [`repoWiki.ts`](pi/repoWiki.ts.md)                                   | Builds the page tree of the wiki view from the Markdown files in a repository's `.docs` folder. |
| [`searchFocus.ts`](pi/searchFocus.ts.md)                             | Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one. |
| [`sortedByValue.ts`](pi/sortedByValue.ts.md)                         | Sorts table rows by one value, ascending or descending, for the Factory sidebar's tables. |
| [`subagents.ts`](pi/subagents.ts.md)                                 | Turns a thread's items into the list of subagents it started, with their status, cost, times and details. |
| [`types.ts`](pi/types.ts.md)                                         | Defines the shapes of Pi's custom messages, commands, models and blocking dialogs as the Pi tab reads them. |
| [`useBrainstorm.ts`](pi/useBrainstorm.ts.md)                         | Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions. |
| [`useFastLaneTasks.ts`](pi/useFastLaneTasks.ts.md)                   | Gives the Plans tab a repository's fast-lane factory tasks and the time they were read. |
| [`usePiSidebar.tsx`](pi/usePiSidebar.tsx.md)                         | Builds the sidebar's Sessions folders: which agent sessions belong to a repository, their status, pins and deletes. |
| [`useSessionWaves.ts`](pi/useSessionWaves.ts.md)                     | Loads the factory work of one agent session: its waves as rows, active agents, cost and brainstorm reference. |
| [`useSkillCommands.ts`](pi/useSkillCommands.ts.md)                   | Supplies the message composer's `/` commands and `@` file suggestions, including the user's skill library. |
| [`useThreadBrowser.tsx`](pi/useThreadBrowser.tsx.md)                 | Shows the web browser an agent is using as a live panel tab that the user can watch and take control of. |
| [`useThreadContextBreakdown.ts`](pi/useThreadContextBreakdown.ts.md) | Loads what fills an agent thread's context window, for the popover in the top bar. |
| [`useThreadFactory.tsx`](pi/useThreadFactory.tsx.md)                 | Connects an agent thread to the agent factory: its Factory panel, the top bar's button, active agents and cost. |
| [`useThreadFindings.tsx`](pi/useThreadFindings.tsx.md)               | The findings of a thread or its whole repository in the Pi tab: the pinned panel and its lasting tab in the file panel. |
| [`useThreadPreview.tsx`](pi/useThreadPreview.tsx.md)                 | Shows the running preview of a thread's code changes in a panel tab or as a whole-window app. |
| [`useThreadRoster.tsx`](pi/useThreadRoster.tsx.md)                   | Shows the subagents an agent thread started and fetches the details of the one the user inspects. |
| [`useThreadSideQuestion.tsx`](pi/useThreadSideQuestion.tsx.md)       | Handles `/btw` side questions: asks them on a hidden copy of the thread, so the main conversation stays untouched. |
| [`useThreadSubagents.ts`](pi/useThreadSubagents.ts.md)               | Gives the current list of subagents of one live agent thread. |
| [`useThreadTurnActions.ts`](pi/useThreadTurnActions.ts.md)           | Lets the user branch an agent thread at a past turn, or edit an earlier prompt and run it again. |
| [`useThreadWork.ts`](pi/useThreadWork.ts.md)                         | The factory work of an agent thread, for the Pi tab's factory part (./useThreadFactory) and the phone's thread screen. |
| [`useThreadWorkspace.tsx`](pi/useThreadWorkspace.tsx.md)             | Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes. |
| [`useWorkspacePreview.ts`](pi/useWorkspacePreview.ts.md)             | The preview of a thread's workspace and what keeps it running (contract thread-workspaces), for the desktop's Pi tab… |
| [`waveAnalytics.ts`](pi/waveAnalytics.ts.md)                         | Defines the columns, cell texts and sorting of the table showing what each agent of a factory wave used and cost. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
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
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/mobile/factory/`](mobile/factory.md)
- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiInsertion`](pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×4 | ×5 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:104-110` |
| [`piSessionRepository`](pi/usePiSidebar.tsx.md#interface-piSessionRepository) | function | ×4 | ×4 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/pi/usePiSidebar.tsx:47-55` |
| [`PiCatalogProps`](pi/PiTopBar.tsx.md#interface-PiCatalogProps) | type | ×3 | ×3 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:58` |
| [`usePiRepositories`](pi/usePiSidebar.tsx.md#interface-usePiRepositories) | function | ×3 | ×3 | The checkouts under `~/git`, empty until read. | `src/frontend/features/pi/usePiSidebar.tsx:37-39` |
| [`Transcript`](../lib/client/state/threadTypes.ts.md#interface-Transcript) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/features/pi/ThreadTranscript.tsx:73` |
| [`newThreadSessionKey`](pi/PiTab.tsx.md#interface-newThreadSessionKey) | function | ×2 | ×3 | The composer key of the launcher in `repo`. | `src/frontend/features/pi/PiTab.tsx:117-119` |
| [`usePiRepositoriesRead`](pi/usePiSidebar.tsx.md#interface-usePiRepositoriesRead) | function | ×2 | ×2 | The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed. | `src/frontend/features/pi/usePiSidebar.tsx:31-34` |
| [`ACTION_LABELS`](pi/ThreadWorkspaceControls.tsx.md#interface-ACTION_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:49` |
| [`ACTION_REQUESTS`](pi/ThreadWorkspaceControls.tsx.md#interface-ACTION_REQUESTS) | constant | ×1 | ×1 |  | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:44-47` |
| [`AgentWindowContext`](pi/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×1 | ×2 |  | `src/frontend/features/pi/agentWindow.ts:10` |
| [`CarriedDraft`](pi/PiTab.tsx.md#interface-CarriedDraft) | interface | ×1 | ×2 | What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. | `src/frontend/features/pi/PiTab.tsx:65-74` |
| [`FactoryScout`](pi/factoryDetail.ts.md#interface-FactoryScout) | interface | ×1 | ×1 | The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types. | `src/frontend/features/pi/factoryDetail.ts:12-21` |
| [`HostPicker`](pi/HostPicker.tsx.md#interface-HostPicker) | function | ×1 | ×1 |  | `src/frontend/features/pi/HostPicker.tsx:17-19` |
| [`LANDING_FAILURES`](pi/ThreadWorkspaceControls.tsx.md#interface-LANDING_FAILURES) | constant | ×1 | ×1 | Why a landing failed, by the factory's `last_land.reason`. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:52-58` |
| [`LaunchHarness`](pi/PiTab.tsx.md#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:77-84` |
| [`PiPanelBar`](pi/PiTopBar.tsx.md#interface-PiPanelBar) | function | ×1 | ×1 | The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar:… | `src/frontend/features/pi/PiTopBar.tsx:353-366` |
| [`PiSessionPicker`](pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:171-295` |
| [`PiTab`](pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×2 | A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a… | `src/frontend/features/pi/PiTab.tsx:151-190` |
| [`PiThinkingSelector`](pi/PiTopBar.tsx.md#interface-PiThinkingSelector) | function | ×1 | ×1 | The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model… | `src/frontend/features/pi/PiTopBar.tsx:73-76` |
| [`PiWorkspacePicker`](pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a Pi session starts in, `None` is a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:69-205` |
| [`PreviewBody`](pi/PreviewBody.tsx.md#interface-PreviewBody) | function | ×1 | ×1 | The preview's state, or its frame once ready; a new `reloadRound` loads the frame again. | `src/frontend/features/pi/PreviewBody.tsx:44-84` |
| [`SessionInbox`](pi/SessionInbox.tsx.md#interface-SessionInbox) | function | ×1 | ×1 | Lists the sessions waiting for the user, unread, running, under review or merge, or changed within `INBOX_AGE_MS`, none… | `src/frontend/features/pi/SessionInbox.tsx:32-97` |
| [`ThreadHeaderProps`](pi/ThreadView.tsx.md#interface-ThreadHeaderProps) | type | ×1 | ×1 | What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read. | `src/frontend/features/pi/ThreadView.tsx:61` |
| [`ThreadTranscript`](pi/ThreadTranscript.tsx.md#interface-ThreadTranscript) | function | ×1 | ×1 | A transcript as turn cards; the last turn is live while the thread runs or streams. | `src/frontend/features/pi/ThreadTranscript.tsx:596-646` |
| [`ThreadView`](pi/ThreadView.tsx.md#interface-ThreadView) | function | ×1 | ×1 | One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests. | `src/frontend/features/pi/ThreadView.tsx:280-536` |
| [`ThreadWork`](pi/useThreadWork.ts.md#interface-ThreadWork) | interface | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWork.ts:14-28` |
| [`UPLOAD_RUNNING`](pi/PiTab.tsx.md#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:62` |
| [`WorkspaceAction`](pi/ThreadWorkspaceControls.tsx.md#interface-WorkspaceAction) | type | ×1 | ×2 |  | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:39` |
| [`imagesAmong`](pi/PiComposer.tsx.md#interface-imagesAmong) | function | ×1 | ×2 |  | `src/frontend/features/pi/PiComposer.tsx:69-71` |
| [`isFramed`](pi/PreviewBody.tsx.md#interface-isFramed) | function | ×1 | ×1 |  | `src/frontend/features/pi/PreviewBody.tsx:39-41` |
| [`legacySessionItem`](pi/LegacySessionTab.tsx.md#interface-legacySessionItem) | function | ×1 | ×1 | The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`. | `src/frontend/features/pi/LegacySessionTab.tsx:27-29` |
| [`offeredActions`](pi/ThreadWorkspaceControls.tsx.md#interface-offeredActions) | function | ×1 | ×2 | The actions the factory accepts in the workspace's state. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:111-116` |
| [`orchestratorDetail`](pi/factoryDetail.ts.md#interface-orchestratorDetail) | function | ×1 | ×1 | An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked… | `src/frontend/features/pi/factoryDetail.ts:36-50` |
| [`piModelFor`](pi/piModels.ts.md#interface-piModelFor) | function | ×1 | ×1 | The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session… | `src/frontend/features/pi/piModels.ts:22-26` |
| [`piModelOf`](pi/piModels.ts.md#interface-piModelOf) | function | ×1 | ×1 | A harness model as the Pi model controls name it: Pi's slug `&lt;provider>/&lt;id>` split at its first slash. | `src/frontend/features/pi/piModels.ts:7-11` |
| [`piSessionFolder`](pi/usePiSidebar.tsx.md#interface-piSessionFolder) | function | ×1 | ×1 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/pi/usePiSidebar.tsx:72-75` |
| [`piSessionTabItem`](pi/LegacySessionTab.tsx.md#interface-piSessionTabItem) | function | ×1 | ×1 | The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript… | `src/frontend/features/pi/LegacySessionTab.tsx:32-35` |
| [`planDetail`](pi/factoryDetail.ts.md#interface-planDetail) | function | ×1 | ×1 | The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification. | `src/frontend/features/pi/factoryDetail.ts:128-138` |
| [`reviewerDetail`](pi/factoryDetail.ts.md#interface-reviewerDetail) | function | ×1 | ×1 | A wave's reviewer: its task reviews, then its wave reviews, each with findings. | `src/frontend/features/pi/factoryDetail.ts:64-73` |
| [`scoutDetail`](pi/factoryDetail.ts.md#interface-scoutDetail) | function | ×1 | ×1 | A scout: its state, concern and questions, then its report once written. | `src/frontend/features/pi/factoryDetail.ts:109-118` |
| [`startPiNotifications`](pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:76-120` |
| [`useHarnessModelPicking`](pi/PiTopBar.tsx.md#interface-useHarnessModelPicking) | function | ×1 | ×1 | What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a… | `src/frontend/features/pi/PiTopBar.tsx:149-172` |
| [`useLaunchHarness`](pi/PiTab.tsx.md#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, picked in the model dropdown's Manage models. | `src/frontend/features/pi/PiTab.tsx:95-114` |
| [`usePiSidebar`](pi/usePiSidebar.tsx.md#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:142-227` |
| [`usePiThreadUnread`](pi/usePiSidebar.tsx.md#interface-usePiThreadUnread) | function | ×1 | ×1 | Whether thread `threadId` changed since the user last read it; false for null. | `src/frontend/features/pi/usePiSidebar.tsx:116-118` |
| [`usePreviewControl`](pi/useWorkspacePreview.ts.md#interface-usePreviewControl) | function | ×1 | ×1 | Starting and stopping the thread's preview for the user. | `src/frontend/features/pi/useWorkspacePreview.ts:51-71` |
| [`useThreadWork`](pi/useThreadWork.ts.md#interface-useThreadWork) | function | ×1 | ×1 | The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none. | `src/frontend/features/pi/useThreadWork.ts:75-91` |
| [`useWorkspacePreview`](pi/useWorkspacePreview.ts.md#interface-useWorkspacePreview) | function | ×1 | ×1 | The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that… | `src/frontend/features/pi/useWorkspacePreview.ts:74-83` |
| [`workspaceStatus`](pi/ThreadWorkspaceControls.tsx.md#interface-workspaceStatus) | function | ×1 | ×1 | The one thing the owner must know first, as the bar's short label. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:90-100` |

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:104-110` · interface · ×4 files · ×5 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones
- `attachments` are stored already and become chips as they are

**`piSessionRepository`** · `src/frontend/features/pi/usePiSidebar.tsx:47-55` · function · ×4 files · ×4 uses

```tsx
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:58` · type · ×3 files · ×3 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

**`usePiRepositories`** · `src/frontend/features/pi/usePiSidebar.tsx:37-39` · function · ×3 files · ×3 uses

```tsx
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git`, empty until read.

**`Transcript`** · `src/frontend/features/pi/ThreadTranscript.tsx:73` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](../lib/client/state/threadTypes.ts.md#interface-Transcript)

**`newThreadSessionKey`** · `src/frontend/features/pi/PiTab.tsx:117-119` · function · ×2 files · ×3 uses

```tsx
export function newThreadSessionKey(repo: string): string
```

The composer key of the launcher in `repo`.

**`usePiRepositoriesRead`** · `src/frontend/features/pi/usePiSidebar.tsx:31-34` · function · ×2 files · ×2 uses

```tsx
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean }
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed.

**`ACTION_LABELS`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:49` · constant · ×1 files · ×1 uses

```tsx
export const ACTION_LABELS: Record<WorkspaceAction | "rename", string>
```

**`ACTION_REQUESTS`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:44-47` · constant · ×1 files · ×1 uses

```tsx
export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>>
```

**`AgentWindowContext`** · `src/frontend/features/pi/agentWindow.ts:10` · constant · ×1 files · ×2 uses

```ts
export const AgentWindowContext
```

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:65-74` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store.

**`FactoryScout`** · `src/frontend/features/pi/factoryDetail.ts:12-21` · interface · ×1 files · ×1 uses

```ts
export interface FactoryScout
```

The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types.

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:17-19` · function · ×1 files · ×1 uses

```tsx
export function HostPicker(props: HostPickerProps)
```

**`LANDING_FAILURES`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:52-58` · constant · ×1 files · ×1 uses

```tsx
export const LANDING_FAILURES: Record<string, string>
```

Why a landing failed, by the factory's `last_land.reason`.

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:77-84` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:353-366` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar: live dot, harness
(a thread's, when it has a choice), thinking, model, then the context readout and `actions`.

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:171-295` · function · ×1 files · ×1 uses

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

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:151-190` · function · ×1 files · ×2 uses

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

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:73-76` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model pills beside it.
Nothing for a model without reasoning (`["off"]`).

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:69-205` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenThread }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

Dropdown that picks the directory a Pi session starts in, `None` is a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest session ran, hovering it lists its newest sessions beside the list, a click on one opens its thread (importing a file first)
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

**`PreviewBody`** · `src/frontend/features/pi/PreviewBody.tsx:44-84` · function · ×1 files · ×1 uses

```tsx
export function PreviewBody({ preview, actions, reloadRound = 0 }: { preview: WorkspacePreview; actions: PreviewStart; reloadRound?: number })
```

The preview's state, or its frame once ready; a new `reloadRound` loads the frame again.

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:32-97` · function · ×1 files · ×1 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void })
```

Lists the sessions waiting for the user, unread, running, under review or merge, or changed within `INBOX_AGE_MS`, none archived, newest first in each group; nothing without one.

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:61` · type · ×1 files · ×1 uses

```tsx
export type ThreadHeaderProps
```

What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read.

**`ThreadTranscript`** · `src/frontend/features/pi/ThreadTranscript.tsx:596-646` · function · ×1 files · ×1 uses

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

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:280-536` · function · ×1 files · ×1 uses

```tsx
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, composerTrailing, insertion, onInserted, lead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, onShell, onSideQuestion, followUps, turnActions, search,
  contextBreakdown, composerRoster, aside,
}: ThreadViewProps)
```

One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests.

- `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
- `lead` leads the next prompt once (a PDF chat's `Text: <path>`, a moved file's new path), `onLeadSent` follows. Commands never carry it
- A refused or failed send keeps the draft and shows why with the composer's notices

**`ThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:14-28` · interface · ×1 files · ×1 uses

```ts
export interface ThreadWork
```

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:62` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

**`WorkspaceAction`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:39` · type · ×1 files · ×2 uses

```tsx
export type WorkspaceAction
```

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:69-71` · function · ×1 files · ×2 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

**`isFramed`** · `src/frontend/features/pi/PreviewBody.tsx:39-41` · function · ×1 files · ×1 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

**`legacySessionItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem
```

The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`.

**`offeredActions`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:111-116` · function · ×1 files · ×2 uses

```tsx
export function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[]
```

The actions the factory accepts in the workspace's state.

**`orchestratorDetail`** · `src/frontend/features/pi/factoryDetail.ts:36-50` · function · ×1 files · ×1 uses

```ts
export function orchestratorDetail(orchestrator: FactoryOrchestrator): string
```

An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked with its answers.

**`piModelFor`** · `src/frontend/features/pi/piModels.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session offers none.

**`piModelOf`** · `src/frontend/features/pi/piModels.ts:7-11` · function · ×1 files · ×1 uses

```ts
export function piModelOf(harness: Harness, model: Model): PiModel
```

A harness model as the Pi model controls name it: Pi's slug `<provider>/<id>` split at its first slash.

**`piSessionFolder`** · `src/frontend/features/pi/usePiSidebar.tsx:72-75` · function · ×1 files · ×1 uses

```tsx
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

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

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:76-120` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:149-172` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a proprietary
harness, its own Manage models. Null without controls, and without models unless the harness can still be switched away.

A hook, not a component, so a bar that swaps between a chat's model and a harness's keeps one dropdown, open across the switch.

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:95-114` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, picked in the model dropdown's Manage models.

The pick is the user's `launch_model` setting: every launcher on every device shares it, and it stays until another harness is picked. Pi is the default.
A kept harness the engine no longer offers falls back to Pi; a kept Claude harness choice starts on Pi's listed `anthropic/<slug>`
(`choiceOnServedHarness`), the setting itself stays until the user picks.

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:142-227` · function · ×1 files · ×1 uses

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

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:116-118` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

Whether thread `threadId` changed since the user last read it; false for null.

**`usePreviewControl`** · `src/frontend/features/pi/useWorkspacePreview.ts:51-71` · function · ×1 files · ×1 uses

```ts
export function usePreviewControl(threadId: string): PreviewControl
```

Starting and stopping the thread's preview for the user.

**`useThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:75-91` · function · ×1 files · ×1 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none.

**`useWorkspacePreview`** · `src/frontend/features/pi/useWorkspacePreview.ts:74-83` · function · ×1 files · ×1 uses

```ts
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null }
```

The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none.

**`workspaceStatus`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:90-100` · function · ×1 files · ×1 uses

```tsx
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus
```

The one thing the owner must know first, as the bar's short label.
