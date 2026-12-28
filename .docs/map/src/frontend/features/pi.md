# `src/frontend/features/pi`

The coding-agent tab: shows and steers an agent's conversation, with panels such as browser, preview and diff.

Here a person starts a coding agent in a repository, follows its conversation, answers its questions and reviews its changes. Despite the name it serves every harness (the program that runs a model as an agent), not only Pi. It also holds the session lists of the sidebar and the Alt+A picker, and shows in the transcript the notices and calls of the agent factory, which runs coding agents in the background.

The first message in an empty tab creates a thread, an agent conversation kept by the agent engine behind the backend; `PiTab.tsx` keeps that message until `ThreadView.tsx` has loaded the thread and sends it. `composerInput.ts` tells shell runs and `/compact` from prompts, and `ThreadView.tsx` sends them on, picking commands and side questions out of the prompts, while `ThreadTranscript.tsx` groups the thread's live items into turns and draws special items through renderers that register themselves on import; while a thread runs in a tab that is not shown, the drawn transcript stands still. `PiTab.tsx` adds the browser, preview, workspace diff and side questions to the file panel through a hook each, and the agent's widgets through the wrapper component of `ThreadWidgets.tsx`. The overviews of the factory (`factory/`) and of the repository's findings (`findings/`) sit in the left sidebar instead and follow the thread in front, which the tab publishes through `frontThread.ts`. The agent engine keeps the conversations, read through the backend; drafts and some view choices stay in the browser.

## Boundaries

- Of `src/frontend/features/factory` imports only `panel/`, because the rest of that directory imports this one; agent pages are opened through the context in `src/frontend/features/factory/panel/agentWindow.ts`, and views must work when no host is there
- Used by the app shell and by the factory, navigation, workbench and mobile features; the phone shares the reading of a thread's factory work, its preview and the model naming, and draws its own screens
- The context breakdown and editing a prompt depend on the harness's reported capabilities, not on its name; shell runs, side questions and `/compact` are not gated by harness; Pi by name matters for the renderers of its extensions' messages, for old Pi sessions and as the launcher's fallback harness
- Components that hold the top bar or composer must not render from the live transcript: a streamed piece of text re-renders what reads the whole transcript, a new or changed item (also a tool's live output) what reads its items
- Code that needs a thread's current items reads the live thread's store, not the drawn transcript, which lags behind in a hidden tab

## Where to change

- Give a tool call or a stored Pi extension message its own look in the transcript (register a renderer and import it in the transcript): `src/frontend/features/pi/ThreadTranscript.tsx`, `src/frontend/features/pi/renderers.ts`
- Add a panel or feature to the agent tab (a hook of its own, joined in the tab): `src/frontend/features/pi/PiTab.tsx`, `src/frontend/features/pi/useThreadPreview.tsx`
- Add a `/` command or change how typed input is interpreted: `src/frontend/features/pi/ThreadView.tsx`, `src/frontend/features/pi/composerInput.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`factory/`](pi/factory.md)                                          | ? |
| [`findings/`](pi/findings.md)                                        | The overview and pages of a repository's findings, and what a user does with them: fix, dismiss, reopen, clean up. |
| [`AgentPicker.tsx`](pi/AgentPicker.tsx.md)                           | The agent in a composer's row (contract thread-agents): picked before a thread starts (`AgentPicker`), named once it… |
| [`BrainstormDiffNotice.tsx`](pi/BrainstormDiffNotice.tsx.md)         | Shows in the transcript which brainstorm changes the supervisor agent received at a turn, as a collapsed card. |
| [`BrowserPanel.tsx`](pi/BrowserPanel.tsx.md)                         | File panel tab showing the agent's live browser, where the user can take control and send mouse and keyboard input. |
| [`BtwPanel.tsx`](pi/BtwPanel.tsx.md)                                 | File panel tab for `/btw` side questions: the current question with its answer and follow-ups, earlier ones collapsed. |
| [`ContextUsagePopover.tsx`](pi/ContextUsagePopover.tsx.md)           | Popover on the top bar's context readout that breaks down what fills a thread's context window. |
| [`FactoryCard.tsx`](pi/FactoryCard.tsx.md)                           | Draws a factory card, the collapsible event the agent factory posts into a transcript about a task, wave or plan. |
| [`FactoryNoticeRows.tsx`](pi/FactoryNoticeRows.tsx.md)               | The one transcript row for factory notices that arrived together, opening to what each of them says. |
| [`FactoryNotices.tsx`](pi/FactoryNotices.tsx.md)                     | Shows the agent factory's notices in a session's transcript, as a factory event card or as plain text. |
| [`FactoryTool.tsx`](pi/FactoryTool.tsx.md)                           | Shows an agent's calls to the agent factory in the transcript as readable rows or cards. |
| [`FoldedContext.tsx`](pi/FoldedContext.tsx.md)                       | Works out which conversation turns an agent folded out of its context and draws the row that stands in for them |
| [`HostPicker.tsx`](pi/HostPicker.tsx.md)                             | The host button (a computer icon) of a new session's composer: every host of the network (`/api/machines/hosts`), this… |
| [`InjectedContext.tsx`](pi/InjectedContext.tsx.md)                   | Draws the thin transcript line for text the system put into an agent's context, such as an ended background process |
| [`LegacySessionTab.tsx`](pi/LegacySessionTab.tsx.md)                 | Opens tabs that still point to an old Pi session: moves them to the matching thread or shows a read-only transcript |
| [`MemoryTool.tsx`](pi/MemoryTool.tsx.md)                             | Shows an agent's reads and changes of its long-term memory as readable rows in the transcript |
| [`PiComposer.tsx`](pi/PiComposer.tsx.md)                             | The message box of agent threads: sends prompts, shell commands and attachments, and answers the agent's questions. |
| [`PiSearchBar.tsx`](pi/PiSearchBar.tsx.md)                           | Small bar above a thread's transcript for stepping through search hits and clearing the search |
| [`PiSessionPicker.tsx`](pi/PiSessionPicker.tsx.md)                   | The Alt+A panel to find, preview, pin, open, archive and delete the user's coding-agent sessions |
| [`PiTab.tsx`](pi/PiTab.tsx.md)                                       | The coding-agent tab: shows one agent thread with all its panels, or the start screen that creates a new one |
| [`PiTopBar.tsx`](pi/PiTopBar.tsx.md)                                 | Header controls of an agent thread: harness, model and thinking pickers, context use, cost and running agents |
| [`PiWorkspacePicker.tsx`](pi/PiWorkspacePicker.tsx.md)               | Project dropdown of an empty chat's composer: picks the folder in which the first message starts an agent thread. |
| [`PreviewAppView.tsx`](pi/PreviewAppView.tsx.md)                     | Full-window view of a thread workspace's live preview, with a slim bar that leads back to gigachad. |
| [`PreviewBody.tsx`](pi/PreviewBody.tsx.md)                           | Draws a session's app preview, as a sandboxed frame or as its starting, stopped or failed state. |
| [`PrunedContext.tsx`](pi/PrunedContext.tsx.md)                       | Shows which tool calls were pruned from the model's context and lets the user bring them back into view. |
| [`RepoWiki.tsx`](pi/RepoWiki.tsx.md)                                 | Wiki view of a repository's .docs folder: a page tree beside the selected page rendered as markdown. |
| [`SessionInbox.tsx`](pi/SessionInbox.tsx.md)                         | The sidebar's inbox: agent sessions that need attention or are recent, grouped, with rename and archive. |
| [`ShellNotices.tsx`](pi/ShellNotices.tsx.md)                         | Shows the end of an agent's background shell session as one line in the transcript, and hides successful ones. |
| [`ShellOutput.tsx`](pi/ShellOutput.tsx.md)                           | Shows a shell command the user ran from the composer with ! or !! in the transcript, with its output. |
| [`SubagentMessages.tsx`](pi/SubagentMessages.tsx.md)                 | Shows messages from subagents and other sessions in the transcript as folded one-line cards. |
| [`ThreadAsk.tsx`](pi/ThreadAsk.tsx.md)                               | A question about a passage, answered at the passage: by a hidden thread of its own (`open`), so the chat is untouched. |
| [`ThreadPlot.tsx`](pi/ThreadPlot.tsx.md)                             | A plot the thread's agent showed (tool `show_plot`): drawn in the transcript under its name. |
| [`ThreadPreviewPanel.tsx`](pi/ThreadPreviewPanel.tsx.md)             | The Preview tab of the file panel: the running app of a thread's workspace in a frame, or why it is not running. |
| [`ThreadTranscript.tsx`](pi/ThreadTranscript.tsx.md)                 | Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness. |
| [`ThreadView.tsx`](pi/ThreadView.tsx.md)                             | The complete view of one agent thread on any harness: header, conversation and composer, in a tab or a side panel. |
| [`ThreadWidgets.tsx`](pi/ThreadWidgets.tsx.md)                       | Shows the HTML widgets and files an agent presents to the user, as transcript rows and tabs of the file panel. |
| [`ThreadWorkspaceControls.tsx`](pi/ThreadWorkspaceControls.tsx.md)   | Branch button in a thread's composer row: shows where the session is and how its work gets to the target branch. |
| [`VideoPreview.tsx`](pi/VideoPreview.tsx.md)                         | Shows the video frames a model was given for a pasted video, with their times and the file's metadata |
| [`WorktreeNote.tsx`](pi/WorktreeNote.tsx.md)                         | The note in the composer row of a session that works in the main checkout because its repository gives no worktrees:… |
| [`ZettelkastenEdit.tsx`](pi/ZettelkastenEdit.tsx.md)                 | The link below a file change in a Pi transcript whose file is a zettelkasten note: a new note is shown by its card… |
| [`btw.ts`](pi/btw.ts.md)                                             | Rules of `/btw` side questions: recognises the command and rebuilds questions and answers from a hidden forked thread |
| [`composerInput.ts`](pi/composerInput.ts.md)                         | Decides what a message typed to a Pi agent means and suggests `/` commands, `$` skills and `@` files while typing |
| [`contextUsage.ts`](pi/contextUsage.ts.md)                           | Computes what fills an agent thread's context window: labelled parts, their details and the shares of the usage bar |
| [`factoryCard.ts`](pi/factoryCard.ts.md)                             | Reads and checks the event cards the agent factory attaches to its notices, and derives what their view needs |
| [`factoryView.tsx`](pi/factoryView.tsx.md)                           | Shows factory events in a chat transcript as cards or as the agent's raw text, with a switch per tab and per card |
| [`frontThread.ts`](pi/frontThread.ts.md)                             | The agent thread in front, for the overviews of the left sidebar, which lie outside of every tab: whose repository and… |
| [`notifications.ts`](pi/notifications.ts.md)                         | Decides when desktop notifications tell the user that an agent thread finished, failed or waits for an answer |
| [`openFile.tsx`](pi/openFile.tsx.md)                                 | Opens the file an agent thread's `/files` command picked in the tab's file panel, and shows it as a transcript row |
| [`piModels.ts`](pi/piModels.ts.md)                                   | How a harness model, Pi's own model naming and the catalog's selectors name the same model. No UI: the phone uses it… |
| [`renderers.ts`](pi/renderers.ts.md)                                 | Lets a feature register its own card for a Pi extension's custom messages or for a tool call in the transcript. |
| [`repoWiki.ts`](pi/repoWiki.ts.md)                                   | Builds the page tree of the wiki view from the Markdown files in a repository's `.docs` folder. |
| [`searchFocus.ts`](pi/searchFocus.ts.md)                             | Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one. |
| [`types.ts`](pi/types.ts.md)                                         | Defines the shapes of Pi's custom messages, commands, models and blocking dialogs as the Pi tab reads them. |
| [`usePiSidebar.tsx`](pi/usePiSidebar.tsx.md)                         | Builds the sidebar's Sessions folders: the rows of a directory's agent sessions, with status, pins and deletes. |
| [`useSkillCommands.ts`](pi/useSkillCommands.ts.md)                   | Supplies the message composer's `/` commands and `@` file suggestions, including the user's skill library. |
| [`useThreadBrowser.tsx`](pi/useThreadBrowser.tsx.md)                 | Shows the web browser an agent is using as a live panel tab that the user can watch and take control of. |
| [`useThreadContextBreakdown.ts`](pi/useThreadContextBreakdown.ts.md) | Loads what fills an agent thread's context window, for the popover in the top bar. |
| [`useThreadPreview.tsx`](pi/useThreadPreview.tsx.md)                 | Puts a session's app preview into the agent tab: its panel tab, its buttons and the whole-window view. |
| [`useThreadSideQuestion.tsx`](pi/useThreadSideQuestion.tsx.md)       | Handles `/btw` side questions: asks them on a hidden copy of the thread, so the main conversation stays untouched. |
| [`useThreadTurnActions.ts`](pi/useThreadTurnActions.ts.md)           | Lets the user branch an agent thread at a past turn, or edit an earlier prompt and run it again. |
| [`useThreadWork.ts`](pi/useThreadWork.ts.md)                         | The factory work of an agent thread, for the Pi tab, the sidebar's factory overview and its analytics (./factory/) and… |
| [`useThreadWorkspace.tsx`](pi/useThreadWorkspace.tsx.md)             | Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes. |
| [`useUnmergedConfirmation.tsx`](pi/useUnmergedConfirmation.tsx.md)   | Asks before a session with unmerged work is archived or deleted, for every desktop list that does so; the phone asks in… |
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
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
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
| [`PiInsertion`](pi/PiComposer.tsx.md#interface-PiInsertion) | interface | ×4 | ×5 | Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from… | `src/frontend/features/pi/PiComposer.tsx:117-123` |
| [`PiCatalogProps`](pi/PiTopBar.tsx.md#interface-PiCatalogProps) | type | ×3 | ×4 | The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. | `src/frontend/features/pi/PiTopBar.tsx:57` |
| [`ThreadAsk`](pi/ThreadAsk.tsx.md#interface-ThreadAsk) | function | ×2 | ×2 |  | `src/frontend/features/pi/ThreadAsk.tsx:23-89` |
| [`newThreadSessionKey`](pi/PiTab.tsx.md#interface-newThreadSessionKey) | function | ×2 | ×3 | The composer key of the launcher in `repo`. | `src/frontend/features/pi/PiTab.tsx:129-131` |
| [`piDraftKey`](pi/composerInput.ts.md#interface-piDraftKey) | function | ×2 | ×3 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/pi/composerInput.ts:23-25` |
| [`CarriedDraft`](pi/PiTab.tsx.md#interface-CarriedDraft) | interface | ×1 | ×2 | What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store. | `src/frontend/features/pi/PiTab.tsx:75-86` |
| [`FactoryNoticeBody`](pi/FactoryNoticeRows.tsx.md#interface-FactoryNoticeBody) | function | ×1 | ×1 | What a notice says beyond its title and a merged wave's summary. | `src/frontend/features/pi/FactoryNoticeRows.tsx:35-46` |
| [`HostPicker`](pi/HostPicker.tsx.md#interface-HostPicker) | function | ×1 | ×1 |  | `src/frontend/features/pi/HostPicker.tsx:22-24` |
| [`LaunchHarness`](pi/PiTab.tsx.md#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:89-96` |
| [`PiPanelBar`](pi/PiTopBar.tsx.md#interface-PiPanelBar) | function | ×1 | ×1 | The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar:… | `src/frontend/features/pi/PiTopBar.tsx:346-359` |
| [`PiSessionPicker`](pi/PiSessionPicker.tsx.md#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:186-345` |
| [`PiTab`](pi/PiTab.tsx.md#interface-PiTab) | function | ×1 | ×2 | A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a… | `src/frontend/features/pi/PiTab.tsx:146-185` |
| [`PiThinkingSelector`](pi/PiTopBar.tsx.md#interface-PiThinkingSelector) | function | ×1 | ×1 | The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model… | `src/frontend/features/pi/PiTopBar.tsx:72-75` |
| [`PiWorkspacePicker`](pi/PiWorkspacePicker.tsx.md#interface-PiWorkspacePicker) | function | ×1 | ×1 | Dropdown that picks the directory a Pi session starts in, `None` is a plain chat. | `src/frontend/features/pi/PiWorkspacePicker.tsx:70-206` |
| [`PreviewBody`](pi/PreviewBody.tsx.md#interface-PreviewBody) | function | ×1 | ×1 | The preview's state, or its frame once ready; a new `reloadRound` loads the frame again. | `src/frontend/features/pi/PreviewBody.tsx:79-119` |
| [`SessionInbox`](pi/SessionInbox.tsx.md#interface-SessionInbox) | function | ×1 | ×1 | Lists the sessions pinned, waiting for the user, unread, running, under review or merge, with a wave at work or… | `src/frontend/features/pi/SessionInbox.tsx:86-155` |
| [`ThreadHeaderProps`](pi/ThreadView.tsx.md#interface-ThreadHeaderProps) | type | ×1 | ×1 | What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read. | `src/frontend/features/pi/ThreadView.tsx:68` |
| [`ThreadPlot`](pi/ThreadPlot.tsx.md#interface-ThreadPlot) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadPlot.tsx:18-28` |
| [`ThreadTab`](pi/PiTab.tsx.md#interface-ThreadTab) | function | ×1 | ×1 | A Pi tab's thread with every part of the Pi tab: its controls in the tab's top bar, its agent, the repo, its state and… | `src/frontend/features/pi/PiTab.tsx:209-254` |
| [`ThreadTranscript`](pi/ThreadTranscript.tsx.md#interface-ThreadTranscript) | function | ×1 | ×1 | A transcript as turn cards; the last turn is live while the thread runs or streams. | `src/frontend/features/pi/ThreadTranscript.tsx:642-696` |
| [`ThreadView`](pi/ThreadView.tsx.md#interface-ThreadView) | function | ×1 | ×1 | One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests. | `src/frontend/features/pi/ThreadView.tsx:346-631` |
| [`ThreadWork`](pi/useThreadWork.ts.md#interface-ThreadWork) | interface | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWork.ts:14-28` |
| [`Transcript`](../lib/client/state/threadTypes.ts.md#interface-Transcript) | re-export | ×1 | ×3 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/features/pi/ThreadTranscript.tsx:79` |
| [`UPLOAD_RUNNING`](pi/PiTab.tsx.md#interface-UPLOAD_RUNNING) | constant | ×1 | ×1 | Why a folder is not switched yet: the composer that uploads goes with the old one. | `src/frontend/features/pi/PiTab.tsx:72` |
| [`WaveSummaries`](pi/FactoryNoticeRows.tsx.md#interface-WaveSummaries) | function | ×1 | ×1 | The summaries among `notices`, for below their row. | `src/frontend/features/pi/FactoryNoticeRows.tsx:29-32` |
| [`forkOf`](pi/ThreadAsk.tsx.md#interface-forkOf) | constant | ×1 | ×1 | Forks the chat `threadId` answers, which a document's may have to open first. | `src/frontend/features/pi/ThreadAsk.tsx:21` |
| [`imagesAmong`](pi/PiComposer.tsx.md#interface-imagesAmong) | function | ×1 | ×3 |  | `src/frontend/features/pi/PiComposer.tsx:82-84` |
| [`isFramed`](pi/PreviewBody.tsx.md#interface-isFramed) | function | ×1 | ×1 |  | `src/frontend/features/pi/PreviewBody.tsx:46-48` |
| [`legacySessionItem`](pi/LegacySessionTab.tsx.md#interface-legacySessionItem) | function | ×1 | ×1 | The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`. | `src/frontend/features/pi/LegacySessionTab.tsx:27-29` |
| [`piModelFor`](pi/piModels.ts.md#interface-piModelFor) | function | ×1 | ×1 | The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session… | `src/frontend/features/pi/piModels.ts:22-26` |
| [`piModelOf`](pi/piModels.ts.md#interface-piModelOf) | function | ×1 | ×1 | A harness model as the Pi model controls name it: Pi's slug `&lt;provider>/&lt;id>` split at its first slash. | `src/frontend/features/pi/piModels.ts:7-11` |
| [`piSessionTabItem`](pi/LegacySessionTab.tsx.md#interface-piSessionTabItem) | function | ×1 | ×1 | The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript… | `src/frontend/features/pi/LegacySessionTab.tsx:32-35` |
| [`startPiNotifications`](pi/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the runs of the user's threads; returns the stop. | `src/frontend/features/pi/notifications.ts:71-107` |
| [`useHarnessModelPicking`](pi/PiTopBar.tsx.md#interface-useHarnessModelPicking) | function | ×1 | ×1 | What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a… | `src/frontend/features/pi/PiTopBar.tsx:147-170` |
| [`useLaunchHarness`](pi/PiTab.tsx.md#interface-useLaunchHarness) | function | ×1 | ×1 | The harness and model a new thread starts on, picked in the model dropdown's Manage models. | `src/frontend/features/pi/PiTab.tsx:107-126` |
| [`usePiSidebar`](pi/usePiSidebar.tsx.md#interface-usePiSidebar) | function | ×1 | ×1 | Sidebar rows for Pi coding sessions. Workbench `document` chats stay with their file (G5). | `src/frontend/features/pi/usePiSidebar.tsx:88-173` |
| [`usePiThreadUnread`](pi/usePiSidebar.tsx.md#interface-usePiThreadUnread) | function | ×1 | ×1 | Whether thread `threadId` changed since the user last read it; false for null. | `src/frontend/features/pi/usePiSidebar.tsx:62-64` |
| [`usePreviewControl`](pi/useWorkspacePreview.ts.md#interface-usePreviewControl) | function | ×1 | ×1 | Starting and stopping the thread's preview for the user. | `src/frontend/features/pi/useWorkspacePreview.ts:88-145` |
| [`useThreadWork`](pi/useThreadWork.ts.md#interface-useThreadWork) | function | ×1 | ×1 | The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none. | `src/frontend/features/pi/useThreadWork.ts:75-91` |
| [`useUnmergedConfirmation`](pi/useUnmergedConfirmation.tsx.md#interface-useUnmergedConfirmation) | function | ×1 | ×1 |  | `src/frontend/features/pi/useUnmergedConfirmation.tsx:12-45` |
| [`useWorkspacePreview`](pi/useWorkspacePreview.ts.md#interface-useWorkspacePreview) | function | ×1 | ×1 | The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that… | `src/frontend/features/pi/useWorkspacePreview.ts:148-157` |

**`PiInsertion`** · `src/frontend/features/pi/PiComposer.tsx:117-123` · interface · ×4 files · ×5 uses

```tsx
export interface PiInsertion
```

Text or files put into the composer from outside (a quoted selection, a canvas screenshot), `id` tells one request from the next.

- `text` with a `label` is staged as a composer chip, without one it is appended to the draft
- `files` are attached like pasted files, images go to Pi as image blocks, videos are mentioned like pasted ones
- `attachments` are stored already and become chips as they are

**`PiCatalogProps`** · `src/frontend/features/pi/PiTopBar.tsx:57` · type · ×3 files · ×4 uses

```tsx
export type PiCatalogProps
```

The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models.

**`ThreadAsk`** · `src/frontend/features/pi/ThreadAsk.tsx:23-89` · function · ×2 files · ×2 uses

```tsx
export function ThreadAsk({ passage, isHidden, onClose, open }: AskProps & { open: () => Promise<ThreadSummary> })
```

**`newThreadSessionKey`** · `src/frontend/features/pi/PiTab.tsx:129-131` · function · ×2 files · ×3 uses

```tsx
export function newThreadSessionKey(repo: string): string
```

The composer key of the launcher in `repo`.

**`piDraftKey`** · `src/frontend/features/pi/composerInput.ts:23-25` · function · ×2 files · ×3 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

**`CarriedDraft`** · `src/frontend/features/pi/PiTab.tsx:75-86` · interface · ×1 files · ×2 uses

```tsx
export interface CarriedDraft
```

What an empty composer's folder pick brings into the launcher; its text and chips move through the draft's store.

**`FactoryNoticeBody`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:35-46` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeBody({ notice }: { notice: FactoryNotice })
```

What a notice says beyond its title and a merged wave's summary.

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:22-24` · function · ×1 files · ×1 uses

```tsx
export function HostPicker(props: HostPickerProps)
```

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:89-96` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

**`PiPanelBar`** · `src/frontend/features/pi/PiTopBar.tsx:346-359` · function · ×1 files · ×1 uses

```tsx
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode })
```

The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar: live dot, harness
(a thread's, when it has a choice), thinking, model, then the context readout and `actions`.

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:186-345` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
- A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
- Picking a session opens it, or switches to the tab already showing it
- Ctrl+P pins or unpins the highlighted row, with the panel closed the front tab's thread; a pinned one stays in the sidebar's inbox
- Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
- The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it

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

**`PiThinkingSelector`** · `src/frontend/features/pi/PiTopBar.tsx:72-75` · function · ×1 files · ×1 uses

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

Dropdown that picks the directory a Pi session starts in, `None` is a plain chat.

- Lists the checkouts under `~/git` (`/api/pi/repos`) and the file mounts, the most recently used first by their coding sessions, searched with a fuzzy finder
- A row shows how long ago its newest session ran, hovering it lists its newest sessions beside the list, a click on one opens its thread (importing a file first)
- Picks any listed folder, the caller refuses one Pi cannot start in (a mount outside `~/git`)
- Hidden without host access, Pi needs it

**`PreviewBody`** · `src/frontend/features/pi/PreviewBody.tsx:79-119` · function · ×1 files · ×1 uses

```tsx
export function PreviewBody({ preview, actions, reloadRound = 0 }: { preview: WorkspacePreview; actions: PreviewStart; reloadRound?: number })
```

The preview's state, or its frame once ready; a new `reloadRound` loads the frame again.

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:86-155` · function · ×1 files · ×1 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void })
```

Lists the sessions pinned, waiting for the user, unread, running, under review or merge, with a wave at work or unmerged work, or changed within `INBOX_AGE_MS`, none archived, newest first in each group; nothing without one.

**`ThreadHeaderProps`** · `src/frontend/features/pi/ThreadView.tsx:68` · type · ×1 files · ×1 uses

```tsx
export type ThreadHeaderProps
```

What a thread view's header shows and changes: a Pi tab's top bar header plus the thread itself, null until first read.

**`ThreadPlot`** · `src/frontend/features/pi/ThreadPlot.tsx:18-28` · function · ×1 files · ×1 uses

```tsx
export function ThreadPlot({ threadId, callId, title }: { threadId: string; callId: string; title: string })
```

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

**`ThreadTranscript`** · `src/frontend/features/pi/ThreadTranscript.tsx:642-696` · function · ×1 files · ×1 uses

```tsx
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, onLoadEarlier, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  /** Receives the turn column, e.g. for passage comments on the answers in it. */
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** Loads the items before the transcript's first one; unset when it is whole. */
  onLoadEarlier?: () => void
  /** A live thread's view (not a read-only session file): only then does Alt+V switch the tab's factory events. */
  interactive?: boolean
})
```

A transcript as turn cards; the last turn is live while the thread runs or streams.

**`ThreadView`** · `src/frontend/features/pi/ThreadView.tsx:346-631` · function · ×1 files · ×1 uses

```tsx
export function ThreadView({
  threadId, cwd, files, layout = "docked", renderHeader, composerLeading, composerTrailing, insertion, onInserted, lead: ownLead, onLeadSent,
  firstSubmit = null, onFirstSubmitted, outgoing = null, onShell, onSideQuestion, turnActions, search,
  contextBreakdown, aside,
}: ThreadViewProps)
```

One agent thread: its header (`renderHeader`), transcript and composer, with its open secret requests.

- `insertion` goes into the composer once it is enabled (a quote, a canvas screenshot), `onInserted` follows
- `lead`, else one a document attached to the thread owes (`owedLeads`), leads the next prompt once (a PDF chat's `Text: <path>`, a moved file's new path), `onLeadSent` follows. Commands never carry it
- A refused or failed send keeps the draft and shows why with the composer's notices

**`ThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:14-28` · interface · ×1 files · ×1 uses

```ts
export interface ThreadWork
```

**`Transcript`** · `src/frontend/features/pi/ThreadTranscript.tsx:79` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](../lib/client/state/threadTypes.ts.md#interface-Transcript)

**`UPLOAD_RUNNING`** · `src/frontend/features/pi/PiTab.tsx:72` · constant · ×1 files · ×1 uses

```tsx
export const UPLOAD_RUNNING
```

Why a folder is not switched yet: the composer that uploads goes with the old one.

**`WaveSummaries`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:29-32` · function · ×1 files · ×1 uses

```tsx
export function WaveSummaries({ notices }: { notices: readonly FactoryNotice[] })
```

The summaries among `notices`, for below their row.

**`forkOf`** · `src/frontend/features/pi/ThreadAsk.tsx:21` · constant · ×1 files · ×1 uses

```tsx
export const forkOf
```

Forks the chat `threadId` answers, which a document's may have to open first.

**`imagesAmong`** · `src/frontend/features/pi/PiComposer.tsx:82-84` · function · ×1 files · ×3 uses

```tsx
export function imagesAmong(attachments: Attachment[]): Attachment[]
```

**`isFramed`** · `src/frontend/features/pi/PreviewBody.tsx:46-48` · function · ×1 files · ×1 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

**`legacySessionItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem
```

The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`.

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

**`piSessionTabItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:32-35` · function · ×1 files · ×1 uses

```tsx
export async function piSessionTabItem(sessionId: string, repo: string, projectSlug: string | null): Promise<WorkspaceItem>
```

The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript (`LegacySessionTab`).

**`startPiNotifications`** · `src/frontend/features/pi/notifications.ts:71-107` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the runs of the user's threads; returns the stop.

**`useHarnessModelPicking`** · `src/frontend/features/pi/PiTopBar.tsx:147-170` · function · ×1 files · ×1 uses

```tsx
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null)
```

What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a proprietary
harness, its own Manage models. Null without controls, and without models unless the harness can still be switched away.

A hook, not a component, so a bar that swaps between a chat's model and a harness's keeps one dropdown, open across the switch.

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:107-126` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The harness and model a new thread starts on, picked in the model dropdown's Manage models.

The pick is the user's `launch_model` setting: every launcher on every device shares it, and it stays until another harness is picked. Pi is the default.
A kept harness the engine no longer offers falls back to Pi; a kept Claude harness choice starts on Pi's listed `anthropic/<slug>`
(`choiceOnServedHarness`), the setting itself stays until the user picks.

**`usePiSidebar`** · `src/frontend/features/pi/usePiSidebar.tsx:88-173` · function · ×1 files · ×1 uses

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
- Sessions pin from their row's menu and delete with its trash button; the caller renders `dialog`, which asks before unmerged work goes out of view

**`usePiThreadUnread`** · `src/frontend/features/pi/usePiSidebar.tsx:62-64` · function · ×1 files · ×1 uses

```tsx
export function usePiThreadUnread(threadId: string | null): boolean
```

Whether thread `threadId` changed since the user last read it; false for null.

**`usePreviewControl`** · `src/frontend/features/pi/useWorkspacePreview.ts:88-145` · function · ×1 files · ×1 uses

```ts
export function usePreviewControl(threadId: string): PreviewControl
```

Starting and stopping the thread's preview for the user.

**`useThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:75-91` · function · ×1 files · ×1 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none.

**`useUnmergedConfirmation`** · `src/frontend/features/pi/useUnmergedConfirmation.tsx:12-45` · function · ×1 files · ×1 uses

```tsx
export function useUnmergedConfirmation(): {
  /** Whether to archive or delete the thread: true at once without unmerged work, else the user's answer. `onAsk` runs before the question shows. */
  confirmRemoval: (threadId: string, title: string, action: Removal, onAsk?: () => void) => Promise<boolean>
  dialog: ReactNode
}
```

**`useWorkspacePreview`** · `src/frontend/features/pi/useWorkspacePreview.ts:148-157` · function · ×1 files · ×1 uses

```ts
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null }
```

The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none.
