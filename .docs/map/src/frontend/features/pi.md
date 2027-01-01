# `src/frontend/features/pi`

The coding-agent tab: shows and steers an agent's conversation, with panels such as browser, preview and diff.

Here a person starts a coding agent in a repository, follows its conversation, answers its questions and reviews its changes. Despite the name it serves every harness (the program that runs a model as an agent), not only Pi. It also holds the session lists of the sidebar, of the Alt+A picker and of a document's chat, the repository map view, and the transcript's rows for the notices and calls of the agent factory (which runs coding agents in the background) and for the agent's calls to its memory tools.

The first message in an empty tab creates a thread, an agent conversation kept by the agent engine behind the backend; `PiTab.tsx` keeps that message until `ThreadView.tsx` has loaded the thread and sends it. `composerInput.ts` tells shell runs and `/compact` from prompts, and `ThreadView.tsx` sends them on, picking commands and side questions out of the prompts, while `ThreadTranscript.tsx` groups the thread's live items into turns and draws special items through renderers that register themselves on import; while a thread runs in a tab that is not shown, the drawn transcript stands still. Reads beside the transcript, such as side questions, secret requests and the context breakdown, wait for the thread tab's first paint (`PiTab.tsx`). `PiTab.tsx` adds the browser, preview, workspace diff and side questions to the file panel through a hook each, and the agent's widgets through the wrapper component of `ThreadWidgets.tsx`. The overviews of the factory (`factory/`) and of the repository's findings (`findings/`) sit in the left sidebar instead and follow the thread in front, which the tab publishes through `frontThread.ts`. The agent engine keeps the conversations, read through the backend; drafts and some view choices stay in the browser.

## Boundaries

- Of `src/frontend/features/factory` imports only `panel/`, because the rest of that directory imports this one; agent pages are opened through the context in `src/frontend/features/factory/panel/agentWindow.ts`, and views must work when no host is there
- Used by the app shell and by the factory, navigation, workbench and mobile features; the phone shares the reading of a thread's factory work, its preview, its subagents and the model naming, and draws its own screens
- The context breakdown and editing a prompt depend on the harness's reported capabilities, not on its name (`useThreadContextBreakdown.ts`, `useThreadTurnActions.ts`); shell runs, side questions and `/compact` are not gated by harness; Pi by name matters for the renderers of its extensions' messages, for old Pi sessions and as the launcher's fallback harness
- A streamed piece of text must not re-render the top bar or the composer, so hooks that read transcript items stay outside the thread tab's own component (`PiTab.tsx`)
- A tab switch is to render only the few small parts of a thread view that depend on being in front, so `ThreadView.tsx` asks for that state when it needs it instead of rendering from it (`ThreadView.tsx`)
- The drawn transcript lags behind in a hidden tab (`ThreadView.tsx`), so code that needs a thread's current items has to read the live thread's store

## Where to change

- Give a tool call or a stored Pi extension message its own look in the transcript (register a renderer and import it in the transcript): `src/frontend/features/pi/ThreadTranscript.tsx`, `src/frontend/features/pi/renderers.ts`
- Add a panel or feature to the agent tab (a hook of its own, joined in the tab): `src/frontend/features/pi/PiTab.tsx`, `src/frontend/features/pi/useThreadPreview.tsx`
- Add a `/` command or change how typed input is interpreted: `src/frontend/features/pi/ThreadView.tsx`, `src/frontend/features/pi/composerInput.ts`
- Change how a thread's working subagents and factory agents are listed: `src/frontend/features/pi/ThreadAgents.tsx`, `src/frontend/features/pi/ThreadSubagents.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`factory/`](pi/factory.md)                                          | Shows the agent factory beside an agent thread: its repository's plans, single entries, analytics and agent docs. |
| [`findings/`](pi/findings.md)                                        | The overview and pages of a repository's findings, and what a user does with them: fix, dismiss, reopen, clean up. |
| [`repo-map/`](pi/repo-map.md)                                        | ? |
| [`AgentPicker.tsx`](pi/AgentPicker.tsx.md)                           | Picks the agent for a new thread in the composer row, and names it with its problems once the thread runs. |
| [`BrainstormDiffNotice.tsx`](pi/BrainstormDiffNotice.tsx.md)         | Shows in the transcript which brainstorm changes the supervisor agent received at a turn, as a collapsed card. |
| [`BrowserPanel.tsx`](pi/BrowserPanel.tsx.md)                         | File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input. |
| [`BtwPanel.tsx`](pi/BtwPanel.tsx.md)                                 | File panel tab for `/btw` side questions: the current question with its answer and follow-ups, earlier ones collapsed. |
| [`ContextRow.tsx`](pi/ContextRow.tsx.md)                             | The dashed row that folds out context the harness changed or someone gave the agent, and what keeps a row at its place… |
| [`ContextUsagePopover.tsx`](pi/ContextUsagePopover.tsx.md)           | Popover on a thread's context readout that breaks down what fills its context window. |
| [`FactoryCard.tsx`](pi/FactoryCard.tsx.md)                           | Draws a factory card, the collapsible event the agent factory posts into a transcript about a task, wave or plan. |
| [`FactoryNoticeRows.tsx`](pi/FactoryNoticeRows.tsx.md)               | The one transcript row for factory notices that arrived together, opening to what each of them says. |
| [`FactoryNotices.tsx`](pi/FactoryNotices.tsx.md)                     | Shows the agent factory's `factory-notice` messages in a transcript, as a factory event card or as plain text. |
| [`FactoryTool.tsx`](pi/FactoryTool.tsx.md)                           | Shows an agent's calls to the agent factory in the transcript as readable rows or cards. |
| [`FoldedContext.tsx`](pi/FoldedContext.tsx.md)                       | Works out which conversation turns an agent folded out of its context and draws the row that stands in for them |
| [`HostPicker.tsx`](pi/HostPicker.tsx.md)                             | Button in a new session's composer that opens another host's app, taking the draft's text along. |
| [`InjectedContext.tsx`](pi/InjectedContext.tsx.md)                   | Draws the thin transcript line for text the system put into an agent's context, such as an ended background process |
| [`LegacySessionTab.tsx`](pi/LegacySessionTab.tsx.md)                 | Opens tabs that still point to an old Pi session: moves them to the matching thread or shows a read-only transcript |
| [`MemoryTool.tsx`](pi/MemoryTool.tsx.md)                             | Shows an agent's calls to the user memory tools as one-line transcript rows with their changes. |
| [`OtherSessions.tsx`](pi/OtherSessions.tsx.md)                       | A searchable list of sessions that began elsewhere, for a document's chat to go on with one of them. |
| [`PiComposer.tsx`](pi/PiComposer.tsx.md)                             | The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions. |
| [`PiSearchBar.tsx`](pi/PiSearchBar.tsx.md)                           | Small bar above a thread's transcript for stepping through search hits and clearing the search |
| [`PiSessionPicker.tsx`](pi/PiSessionPicker.tsx.md)                   | The Alt+A panel to find, preview, pin, open, archive and delete the user's coding-agent sessions |
| [`PiTab.tsx`](pi/PiTab.tsx.md)                                       | The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one |
| [`PiTopBar.tsx`](pi/PiTopBar.tsx.md)                                 | Header controls of an agent thread: model and thinking pickers, context use, running factory agents, composer cost. |
| [`PiWorkspacePicker.tsx`](pi/PiWorkspacePicker.tsx.md)               | Project dropdown of an empty chat's composer: picks the folder in which the first message starts an agent thread. |
| [`PreviewAppView.tsx`](pi/PreviewAppView.tsx.md)                     | Full-window view of a thread workspace's live preview, with a slim bar that leads back to gigachad. |
| [`PreviewBody.tsx`](pi/PreviewBody.tsx.md)                           | Draws a session's app preview, as a sandboxed frame or as its starting, stopped or failed state. |
| [`SessionInbox.tsx`](pi/SessionInbox.tsx.md)                         | The sidebar's inbox: agent sessions that need attention or are recent, grouped, with log, rename and archive. |
| [`ShellOutput.tsx`](pi/ShellOutput.tsx.md)                           | Shows a shell command the user ran from the composer with ! or !! in the transcript, with its output. |
| [`SubagentMessages.tsx`](pi/SubagentMessages.tsx.md)                 | Shows messages from subagents and other sessions in the transcript as folded one-line cards. |
| [`ThreadAgents.tsx`](pi/ThreadAgents.tsx.md)                         | The agents working for a thread, its subagents and its factory agents, as one list: behind a count in the top bar while… |
| [`ThreadAsk.tsx`](pi/ThreadAsk.tsx.md)                               | Answers a question about a selected passage beside it, through a hidden thread that leaves the chat alone. |
| [`ThreadPlot.tsx`](pi/ThreadPlot.tsx.md)                             | Draws a plot an agent showed with `show_plot` in the transcript, under its title. |
| [`ThreadPreviewPanel.tsx`](pi/ThreadPreviewPanel.tsx.md)             | The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running. |
| [`ThreadSubagents.tsx`](pi/ThreadSubagents.tsx.md)                   | The subagents a thread started, ended ones included, and the report or error of one. |
| [`ThreadTranscript.tsx`](pi/ThreadTranscript.tsx.md)                 | Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness. |
| [`ThreadView.tsx`](pi/ThreadView.tsx.md)                             | The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel. |
| [`ThreadWidgets.tsx`](pi/ThreadWidgets.tsx.md)                       | Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel. |
| [`ThreadWorkspaceControls.tsx`](pi/ThreadWorkspaceControls.tsx.md)   | Branch button in a thread's composer row: shows where the session is and how its work gets to the target branch. |
| [`VideoPreview.tsx`](pi/VideoPreview.tsx.md)                         | Shows the video frames a model was given for a pasted video, with their times and the file's metadata |
| [`WorktreeNote.tsx`](pi/WorktreeNote.tsx.md)                         | Composer note that a session works in the main checkout because its repository gives no worktrees. |
| [`ZettelkastenEdit.tsx`](pi/ZettelkastenEdit.tsx.md)                 | Adds an "Open note" link under a transcript's `edit` or `write` call that changed a zettelkasten note. |
| [`btw.ts`](pi/btw.ts.md)                                             | Rules of `/btw` side questions: recognises the command and rebuilds questions and answers from a hidden forked thread |
| [`composerInput.ts`](pi/composerInput.ts.md)                         | Decides what a message typed to a Pi agent means and suggests `/` commands, `$` skills and `@` files while typing |
| [`composerTyping.ts`](pi/composerTyping.ts.md)                       | Whether the user is writing a message right now: he typed a moment ago and the message is not sent yet. |
| [`contextUsage.ts`](pi/contextUsage.ts.md)                           | Computes what fills an agent thread's context window: labelled parts, their details and the shares of the usage bar |
| [`factoryCard.ts`](pi/factoryCard.ts.md)                             | Reads and checks the event cards the agent factory attaches to its notices, and derives what their view needs |
| [`factoryView.tsx`](pi/factoryView.tsx.md)                           | Shows factory events in a chat transcript as cards or as the agent's raw text, with a switch per tab and per card |
| [`frontThread.ts`](pi/frontThread.ts.md)                             | Publishes the agent thread in front, so the left sidebar's overviews can follow it and act on it. |
| [`inboxGroups.ts`](pi/inboxGroups.ts.md)                             | Decides which sessions the sidebar inbox lists and in which group each stands. |
| [`notificationRules.ts`](pi/notificationRules.ts.md)                 | The rules of the system notifications: what counts as news of a session, when it is sent and how it is worded. Pure,… |
| [`notifications.ts`](pi/notifications.ts.md)                         | Decides when desktop notifications tell the user that an agent thread finished, failed or waits for an answer |
| [`openFile.tsx`](pi/openFile.tsx.md)                                 | Opens the file an agent thread's `/files` command picked, and shows it as a transcript row. |
| [`piModels.ts`](pi/piModels.ts.md)                                   | Translates a model's name between the harness's form, Pi's provider and id, and catalogue selectors. |
| [`previewPick.ts`](pi/previewPick.ts.md)                             | Pointing at an element of the preview: asks the picker script the preview gate adds to a framed page… |
| [`projectThread.ts`](pi/projectThread.ts.md)                         | Tells a project-wide mode, such as the factory, which agent thread it works with. |
| [`renderers.ts`](pi/renderers.ts.md)                                 | Lets a feature register its own card for a Pi extension's custom messages or for a tool call in the transcript. |
| [`searchFocus.ts`](pi/searchFocus.ts.md)                             | Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one. |
| [`sessionNews.ts`](pi/sessionNews.ts.md)                             | Watches the user's sessions, also while the page is hidden, and tells what became of their runs and merges. |
| [`types.ts`](pi/types.ts.md)                                         | Defines the shapes of Pi's custom messages, commands, models and blocking dialogs as the Pi tab reads them. |
| [`useHeldArrangement.ts`](pi/useHeldArrangement.ts.md)               | Holds the inbox's order still while the pointer is over the list or the keyboard is in it, so that no row moves away… |
| [`usePiSidebar.tsx`](pi/usePiSidebar.tsx.md)                         | Builds the sidebar's Sessions folders with status, pins and deletes, and says what deleting a session does |
| [`useSkillCommands.ts`](pi/useSkillCommands.ts.md)                   | Supplies the message composer's `/` commands and `@` file suggestions, including the user's skill library. |
| [`useThreadBrowser.tsx`](pi/useThreadBrowser.tsx.md)                 | Shows the web browser an agent is using as a live panel tab that the user can watch and take control of. |
| [`useThreadContextBreakdown.ts`](pi/useThreadContextBreakdown.ts.md) | Loads what fills an agent thread's context window, for the popover in the top bar. |
| [`useThreadPreview.tsx`](pi/useThreadPreview.tsx.md)                 | Puts a session's app preview into the agent tab: its panel tab, its buttons and the whole-window view. |
| [`useThreadSideQuestion.tsx`](pi/useThreadSideQuestion.tsx.md)       | Handles `/btw` side questions: asks them on a hidden copy of the thread, so the main conversation stays untouched. |
| [`useThreadTurnActions.ts`](pi/useThreadTurnActions.ts.md)           | Lets the user branch an agent thread at a past turn, or edit an earlier prompt and run it again. |
| [`useThreadWork.ts`](pi/useThreadWork.ts.md)                         | Merges an agent thread's factory work over every id it may be recorded under. |
| [`useThreadWorkspace.tsx`](pi/useThreadWorkspace.tsx.md)             | Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes. |
| [`useUnmergedConfirmation.tsx`](pi/useUnmergedConfirmation.tsx.md)   | Asks the user before a session with unmerged work is archived or deleted. |
| [`useWorkspacePreview.ts`](pi/useWorkspacePreview.ts.md)             | Starts, stops and keeps alive the preview of a thread's workspace, for the desktop's agent tab and the phone. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/conversation/`](conversation.md)
- [`src/frontend/features/conversation/composer/`](conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](conversation/tools.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/editor/diff/`](editor/diff.md)
- [`src/frontend/features/factory/panel/`](factory/panel.md)
- [`src/frontend/features/factory/panel/setup/`](factory/panel/setup.md)
- [`src/frontend/features/settings/`](settings.md)
- [`src/frontend/features/sign-in/`](sign-in.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/features/zettelkasten/`](zettelkasten.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/repo-map/`](../lib/repo-map.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiCatalogProps`](pi/PiTopBar.tsx.md#interface-PiCatalogProps) | type | ×4 | ×5 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:47` |
| [`PiInsertion`](pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×4 | ×5 | Text or files put into the composer from outside, e.g. a quoted selection. | `src/frontend/features/pi/PiComposer.tsx:98-108` |
| [`ThreadAsk`](pi/ThreadAsk.tsx.md#interface-ThreadAsk) | function | ×3 | ×3 | Every question goes to the one thread `open` makes, which is deleted once the card closes. | `src/frontend/features/pi/ThreadAsk.tsx:22-88` |
| [`ReadFront`](pi/usePiSidebar.tsx.md#interface-ReadFront) | type | ×2 | ×2 | The tab in front at the time of the call. | `src/frontend/features/pi/usePiSidebar.tsx:65` |
| [`SessionInbox`](pi/SessionInbox.tsx.md#interface-SessionInbox) | function | ×2 | ×2 | Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its… | `src/frontend/features/pi/SessionInbox.tsx:51-126` |
| [`forkOf`](pi/ThreadAsk.tsx.md#interface-forkOf) | constant | ×2 | ×2 | An `open` for `ThreadAsk` that forks the chat `threadId` names. | `src/frontend/features/pi/ThreadAsk.tsx:19` |
| [`newThreadSessionKey`](pi/composerInput.ts.md#interface-newThreadSessionKey) | function | ×2 | ×3 |  | `src/frontend/features/pi/composerInput.ts:99-101` |
| [`piDraftKey`](pi/composerInput.ts.md#interface-piDraftKey) | function | ×2 | ×3 | The composer's draft key of session `sessionKey`. | `src/frontend/features/pi/composerInput.ts:15-17` |
| [`useThreadWork`](pi/useThreadWork.ts.md#interface-useThreadWork) | function | ×2 | ×2 |  | `src/frontend/features/pi/useThreadWork.ts:80-108` |
| [`AgentList`](pi/ThreadAgents.tsx.md#interface-AgentList) | function | ×1 | ×1 | Newest first per kind; the finished ones in one fold, which is open once nothing else is listed. | `src/frontend/features/pi/ThreadAgents.tsx:210-245` |
| [`CarriedDraft`](pi/PiTab.tsx.md#interface-CarriedDraft) | interface | ×1 | ×2 | What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. | `src/frontend/features/pi/PiTab.tsx:63-73` |
| [`FactoryNoticeBody`](pi/FactoryNoticeRows.tsx.md#interface-FactoryNoticeBody) | function | ×1 | ×1 | What a notice says beyond its title and a merged wave's summary. | `src/frontend/features/pi/FactoryNoticeRows.tsx:30-41` |
| [`HostPicker`](pi/HostPicker.tsx.md#interface-HostPicker) | function | ×1 | ×1 | Hidden without host access and while there is no second host. | `src/frontend/features/pi/HostPicker.tsx:19-21` |
| [`LaunchHarness`](pi/PiTab.tsx.md#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:76-83` |
| [`OtherSessions`](pi/OtherSessions.tsx.md#interface-OtherSessions) | function | ×1 | ×1 | Sessions of the checkout that holds `path` first, then the newest others, without the `linked` ones the document has… | `src/frontend/features/pi/OtherSessions.tsx:16-47` |
| [`PiPanelBar`](pi/PiTopBar.tsx.md#interface-PiPanelBar) | function | ×1 | ×1 | The controls of a thread in a side panel, like a Pi tab's top bar, with a live dot and `actions`. | `src/frontend/features/pi/PiTopBar.tsx:253-268` |
| [`PiPanelHeader`](pi/PiTopBar.tsx.md#interface-PiPanelHeader) | interface | ×1 | ×1 |  | `src/frontend/features/pi/PiTopBar.tsx:49-58` |
| [`PiSessionPicker`](pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | The sessions most recently used first, the front tab's highlighted, filtered by project with Tab and by name or content… | `src/frontend/features/pi/PiSessionPicker.tsx:172-335` |
| [`PiStatusDot`](pi/usePiSidebar.tsx.md#interface-PiStatusDot) | function | ×1 | ×1 | Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it. | `src/frontend/features/pi/usePiSidebar.tsx:54-57` |
| [`PiTab`](pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×2 | The thread of `view`, its Pi session, or else the new-thread launcher, with the controls in the tab's top bar `slots`.… | `src/frontend/features/pi/PiTab.tsx:119-158` |
| [`PiThinkingSelector`](pi/PiTopBar.tsx.md#interface-PiThinkingSelector) | function | ×1 | ×1 | The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`). | `src/frontend/features/pi/PiTopBar.tsx:61-64` |
| [`PiWorkspacePicker`](pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | `None` is a plain chat. Offers any listed folder, also one no agent can start in; hidden without host access. | `src/frontend/features/pi/PiWorkspacePicker.tsx:57-191` |
| [`PreviewBody`](pi/PreviewBody.tsx.md#interface-PreviewBody) | function | ×1 | ×1 | A new `reloadRound` loads the frame again; with `pick` the user points at an element of the page. | `src/frontend/features/pi/PreviewBody.tsx:75-115` |
| [`ThreadComposerUsage`](pi/PiTopBar.tsx.md#interface-ThreadComposerUsage) | function | ×1 | ×1 | An agent thread's cost and cached share, with `subCost` (its factory agents') in brackets; a press lists its agents.… | `src/frontend/features/pi/PiTopBar.tsx:182-198` |
| [`ThreadHeaderProps`](pi/ThreadView.tsx.md#interface-ThreadHeaderProps) | type | ×1 | ×1 | `summary` is null until the thread is first read. | `src/frontend/features/pi/ThreadView.tsx:50` |
| [`ThreadPlot`](pi/ThreadPlot.tsx.md#interface-ThreadPlot) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPlot.tsx:18-28` |
| [`ThreadTab`](pi/PiTab.tsx.md#interface-ThreadTab) | function | ×1 | ×1 | A thread with the Pi tab's top bar, composer row and side panels. | `src/frontend/features/pi/PiTab.tsx:176-222` |
| [`ThreadTranscript`](pi/ThreadTranscript.tsx.md#interface-ThreadTranscript) | function | ×1 | ×1 | The last turn is live while the thread runs or streams. | `src/frontend/features/pi/ThreadTranscript.tsx:458-508` |
| [`ThreadView`](pi/ThreadView.tsx.md#interface-ThreadView) | function | ×1 | ×1 | One agent thread with its header, transcript, composer and open secret requests. A refused or failed send keeps the… | `src/frontend/features/pi/ThreadView.tsx:270-558` |
| [`ThreadWork`](pi/useThreadWork.ts.md#interface-ThreadWork) | interface | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWork.ts:10-28` |
| [`UPLOAD_RUNNING`](pi/PiTab.tsx.md#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:60` |
| [`WaveSummaries`](pi/FactoryNoticeRows.tsx.md#interface-WaveSummaries) | function | ×1 | ×1 | The merged waves' summaries among `notices`, for below their row. | `src/frontend/features/pi/FactoryNoticeRows.tsx:24-27` |
| [`followPickedSession`](pi/factory/snapFactoryView.tsx.md#interface-followPickedSession) | function | ×1 | ×1 | After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without… | `src/frontend/features/pi/factory/snapFactoryView.tsx:73-78` |
| [`imagesAmong`](pi/PiComposer.tsx.md#interface-imagesAmong) | function | ×1 | ×3 |  | `src/frontend/features/pi/PiComposer.tsx:75-77` |
| [`isFramed`](pi/PreviewBody.tsx.md#interface-isFramed) | function | ×1 | ×1 |  | `src/frontend/features/pi/PreviewBody.tsx:42-44` |
| [`legacySessionItem`](pi/LegacySessionTab.tsx.md#interface-legacySessionItem) | function | ×1 | ×1 |  | `src/frontend/features/pi/LegacySessionTab.tsx:21-23` |
| [`listedSubagents`](pi/ThreadAgents.tsx.md#interface-listedSubagents) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadAgents.tsx:65-76` |
| [`piModelFor`](pi/piModels.ts.md#interface-piModelFor) | function | ×1 | ×1 | The model a catalog selector names, preferring the session's own provider to `gateway`. | `src/frontend/features/pi/piModels.ts:22-26` |
| [`piModelOf`](pi/piModels.ts.md#interface-piModelOf) | function | ×1 | ×1 | Splits Pi's `&lt;provider>/&lt;id>` slug at its first slash; a model without one belongs to the harness. | `src/frontend/features/pi/piModels.ts:7-11` |
| [`piSessionTabItem`](pi/LegacySessionTab.tsx.md#interface-piSessionTabItem) | function | ×1 | ×1 | The session's thread tab, else the tab of its read-only transcript. | `src/frontend/features/pi/LegacySessionTab.tsx:26-29` |
| [`sessionRowId`](pi/usePiSidebar.tsx.md#interface-sessionRowId) | constant | ×1 | ×1 | Id of a session's sidebar row. | `src/frontend/features/pi/usePiSidebar.tsx:92` |
| [`startPiNotifications`](pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the user's sessions; returns the stop. | `src/frontend/features/pi/notifications.ts:23-91` |
| [`useHarnessModelPicking`](pi/PiTopBar.tsx.md#interface-useHarnessModelPicking) | function | ×1 | ×1 | A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch | `src/frontend/features/pi/PiTopBar.tsx:116-138` |
| [`useLaunchHarness`](pi/PiTab.tsx.md#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, from the user's `launch_model` setting. Pi without one, or when its… | `src/frontend/features/pi/PiTab.tsx:89-108` |
| [`usePiSidebar`](pi/usePiSidebar.tsx.md#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for agent sessions: worktree sessions under their main checkout, forks under their parent. The caller… | `src/frontend/features/pi/usePiSidebar.tsx:106-186` |
| [`usePreviewControl`](pi/useWorkspacePreview.ts.md#interface-usePreviewControl) | function | ×1 | ×1 |  | `src/frontend/features/pi/useWorkspacePreview.ts:82-139` |
| [`useReadFront`](pi/usePiSidebar.tsx.md#interface-useReadFront) | function | ×1 | ×1 | A stable function: those who only get it do not render on a tab switch. | `src/frontend/features/pi/usePiSidebar.tsx:68-73` |
| [`useThreadSubagents`](pi/ThreadSubagents.tsx.md#interface-useThreadSubagents) | function | ×1 | ×1 | Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works. | `src/frontend/features/pi/ThreadSubagents.tsx:35-50` |
| [`useUnmergedConfirmation`](pi/useUnmergedConfirmation.tsx.md#interface-useUnmergedConfirmation) | function | ×1 | ×1 |  | `src/frontend/features/pi/useUnmergedConfirmation.tsx:12-45` |
| [`useWorkspacePreview`](pi/useWorkspacePreview.ts.md#interface-useWorkspacePreview) | function | ×1 | ×1 | The thread's preview, a running one kept while `isInView`; undefined until the workspace is read (`readError` says why… | `src/frontend/features/pi/useWorkspacePreview.ts:142-151` |

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:47` · type · ×4 files · ×5 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:98-108` · interface · ×4 files · ×5 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside, e.g. a quoted selection.

**`ThreadAsk`** · `src/frontend/features/pi/ThreadAsk.tsx:22-88` · function · ×3 files · ×3 uses

```tsx
export function ThreadAsk({ passage, isHidden, onClose, open }: AskProps & { open: () => Promise<ThreadSummary> })
```

Every question goes to the one thread `open` makes, which is deleted once the card closes.

**`ReadFront`** · `src/frontend/features/pi/usePiSidebar.tsx:65` · type · ×2 files · ×2 uses

```tsx
export type ReadFront
```

The tab in front at the time of the call.

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:51-126` · function · ×2 files · ×2 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem, isSupervisor: boolean) => void })
```

Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its chat, for a factory session with its factory.

**`forkOf`** · `src/frontend/features/pi/ThreadAsk.tsx:19` · constant · ×2 files · ×2 uses

```tsx
export const forkOf
```

An `open` for `ThreadAsk` that forks the chat `threadId` names.

**`newThreadSessionKey`** · `src/frontend/features/pi/composerInput.ts:99-101` · function · ×2 files · ×3 uses

```ts
export function newThreadSessionKey(repo: string): string
```

**`piDraftKey`** · `src/frontend/features/pi/composerInput.ts:15-17` · function · ×2 files · ×3 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The composer's draft key of session `sessionKey`.

**`useThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:80-108` · function · ×2 files · ×2 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

**`AgentList`** · `src/frontend/features/pi/ThreadAgents.tsx:210-245` · function · ×1 files · ×1 uses

```tsx
export function AgentList({ agents, onOpenFactoryAgent }: { agents: readonly ListedAgent[]; onOpenFactoryAgent?: ((id: string) => void) | null })
```

Newest first per kind; the finished ones in one fold, which is open once nothing else is listed.

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:63-73` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store.

**`FactoryNoticeBody`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:30-41` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeBody({ notice }: { notice: FactoryNotice })
```

What a notice says beyond its title and a merged wave's summary.

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:19-21` · function · ×1 files · ×1 uses

```tsx
export function HostPicker(props: HostPickerProps)
```

Hidden without host access and while there is no second host.

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:76-83` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

**`OtherSessions`** · `src/frontend/features/pi/OtherSessions.tsx:16-47` · function · ×1 files · ×1 uses

```tsx
export function OtherSessions({ path, linked, onPick }: { path: string; linked: readonly ThreadSummary[]; onPick: (threadId: string) => void })
```

Sessions of the checkout that holds `path` first, then the newest others, without the `linked` ones the document has already.

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:253-268` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The controls of a thread in a side panel, like a Pi tab's top bar, with a live dot and `actions`.

**`PiPanelHeader`** · `src/frontend/features/pi/PiTopBar.tsx:49-58` · interface · ×1 files · ×1 uses

```tsx
export interface PiPanelHeader
```

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:172-335` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

The sessions most recently used first, the front tab's highlighted, filtered by project with Tab and by name or content when typing.

- Ctrl+P pins the highlighted row, with the panel closed the front tab's thread
- Delete arms a row: Delete again deletes it, `a` archives it, any other key disarms
- Picking an archived session restores it

**`PiStatusDot`** · `src/frontend/features/pi/usePiSidebar.tsx:54-57` · function · ×1 files · ×1 uses

```tsx
export function PiStatusDot({ status, isSupervisor, progress = null }: { status: SessionStatus; isSupervisor?: boolean; progress?: GateProgress | null })
```

Turns cold on screen when the session's cache does; `progress` of its merge shows as an arc around it.

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:119-158` · function · ×1 files · ×2 uses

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

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:61-64` · function · ×1 files · ×1 uses

```tsx
export function PiThinkingSelector({ controls }: { controls: PiModelControls })
```

The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`).

**`PiWorkspacePicker`** · `src/frontend/features/pi/PiWorkspacePicker.tsx:57-191` · function · ×1 files · ×1 uses

```tsx
export function PiWorkspacePicker({ folder, onChange, onOpenThread }: {
  folder: string | null
  onChange: (folder: string | null) => void
  onOpenThread: (thread: ThreadSummary) => void
})
```

`None` is a plain chat. Offers any listed folder, also one no agent can start in; hidden without host access.

**`PreviewBody`** · `src/frontend/features/pi/PreviewBody.tsx:75-115` · function · ×1 files · ×1 uses

```tsx
export function PreviewBody({ preview, actions, reloadRound = 0, pick = null }: { preview: WorkspacePreview; actions: PreviewStart; reloadRound?: number; pick?: PickRequest | null })
```

A new `reloadRound` loads the frame again; with `pick` the user points at an element of the page.

**`ThreadComposerUsage`** · `src/frontend/features/pi/PiTopBar.tsx:182-198` · function · ×1 files · ×1 uses

```tsx
export function ThreadComposerUsage({ threadId, subCost = null, factory }: { threadId: string; subCost?: number | null; factory?: FactoryAgents })
```

An agent thread's cost and cached share, with `subCost` (its factory agents') in brackets; a press lists its agents. Nothing until it used something.

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:50` · type · ×1 files · ×1 uses

```tsx
export type ThreadHeaderProps
```

`summary` is null until the thread is first read.

**`ThreadPlot`** · `src/frontend/features/pi/ThreadPlot.tsx:18-28` · function · ×1 files · ×1 uses

```tsx
export function ThreadPlot({ threadId, callId, title }: { threadId: string; callId: string; title: string })
```

**`ThreadTab`** · `src/frontend/features/pi/PiTab.tsx:176-222` · function · ×1 files · ×1 uses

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

A thread with the Pi tab's top bar, composer row and side panels.

**`ThreadTranscript`** · `src/frontend/features/pi/ThreadTranscript.tsx:458-508` · function · ×1 files · ×1 uses

```tsx
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, onLoadEarlier, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** Loads the items before the transcript's first one; unset when it is whole. */
  onLoadEarlier?: () => void
  /** Unset for a read-only session file: Alt+V then switches nothing. */
  interactive?: boolean
})
```

The last turn is live while the thread runs or streams.

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:270-558` · function · ×1 files · ×1 uses

```tsx
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, composerTrailing, insertion, onInserted, lead: ownLead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, outgoing = null, onShell, onSideQuestion, turnActions, search,
  contextBreakdown, aside,
}: ThreadViewProps)
```

One agent thread with its header, transcript, composer and open secret requests. A refused or failed send keeps the draft
and shows why above the composer.

**`ThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:10-28` · interface · ×1 files · ×1 uses

```ts
export interface ThreadWork
```

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:60` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

**`WaveSummaries`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function WaveSummaries({ notices }: { notices: readonly FactoryNotice[] })
```

The merged waves' summaries among `notices`, for below their row.

**`followPickedSession`** · `src/frontend/features/pi/factory/snapFactoryView.tsx:73-78` · function · ×1 files · ×1 uses

```tsx
export function followPickedSession(threadId: string | null, isSupervisor: boolean)
```

After the session `threadId` was picked from the factory's inbox: its own factory, or none for a session without factory work.

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:75-77` · function · ×1 files · ×3 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

**`isFramed`** · `src/frontend/features/pi/PreviewBody.tsx:42-44` · function · ×1 files · ×1 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

**`legacySessionItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:21-23` · function · ×1 files · ×1 uses

```tsx
export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem
```

**`listedSubagents`** · `src/frontend/features/pi/ThreadAgents.tsx:65-76` · function · ×1 files · ×1 uses

```tsx
export function listedSubagents(threadId: string, subagents: readonly Subagent[]): ListedAgent[]
```

**`piModelFor`** · `src/frontend/features/pi/piModels.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model a catalog selector names, preferring the session's own provider to `gateway`.

**`piModelOf`** · `src/frontend/features/pi/piModels.ts:7-11` · function · ×1 files · ×1 uses

```ts
export function piModelOf(harness: Harness, model: Model): PiModel
```

Splits Pi's `<provider>/<id>` slug at its first slash; a model without one belongs to the harness.

**`piSessionTabItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:26-29` · function · ×1 files · ×1 uses

```tsx
export async function piSessionTabItem(sessionId: string, repo: string, projectSlug: string | null): Promise<WorkspaceItem>
```

The session's thread tab, else the tab of its read-only transcript.

**`sessionRowId`** · `src/frontend/features/pi/usePiSidebar.tsx:92` · constant · ×1 files · ×1 uses

```tsx
export const sessionRowId
```

Id of a session's sidebar row.

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:23-91` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the user's sessions; returns the stop.

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:116-138` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:89-108` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, from the user's `launch_model` setting.
Pi without one, or when its harness is no longer offered.

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:106-186` · function · ×1 files · ×1 uses

```tsx
export function usePiSidebar({ readFront, onOpen, workspaceActions }: {
  readFront: ReadFront
  onOpen?: (item: WorkspaceItem, inNewTab?: boolean) => void
  /** Extra icon actions on a directory row, keyed by its directory, `reportError` fills the section's error line. */
  workspaceActions?: (directory: string, label: string, reportError: (message: string) => void) => NonNullable<FileTreeItem["actions"]>
})
```

Sidebar rows for agent sessions: worktree sessions under their main checkout, forks under their parent.
The caller renders `dialog`, which asks before unmerged work is deleted, and marks the row of the session in front.

**`usePreviewControl`** · `src/frontend/features/pi/useWorkspacePreview.ts:82-139` · function · ×1 files · ×1 uses

```ts
export function usePreviewControl(threadId: string): PreviewControl
```

**`useReadFront`** · `src/frontend/features/pi/usePiSidebar.tsx:68-73` · function · ×1 files · ×1 uses

```tsx
export function useReadFront(): ReadFront
```

A stable function: those who only get it do not render on a tab switch.

**`useThreadSubagents`** · `src/frontend/features/pi/ThreadSubagents.tsx:35-50` · function · ×1 files · ×1 uses

```tsx
export function useThreadSubagents(threadId: string): readonly Subagent[]
```

Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works.

**`useUnmergedConfirmation`** · `src/frontend/features/pi/useUnmergedConfirmation.tsx:12-45` · function · ×1 files · ×1 uses

```tsx
export function useUnmergedConfirmation(): {
  /** True at once without unmerged work, else the user's answer. `onAsk` runs before the question shows. */
  confirmRemoval: (threadId: string, title: string, action: Removal, onAsk?: () => void) => Promise<boolean>
  dialog: ReactNode
}
```

**`useWorkspacePreview`** · `src/frontend/features/pi/useWorkspacePreview.ts:142-151` · function · ×1 files · ×1 uses

```ts
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null }
```

The thread's preview, a running one kept while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none.
