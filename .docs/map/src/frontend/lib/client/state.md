# `src/frontend/lib/client/state`

Shared in-browser copies of backend data, such as projects, documents and agent threads, kept current for all views.

Many views show the same values at once: the sidebar, pickers, tabs and open threads. They share one copy and one request here, so a change made in one place shows in all of them. An agent thread is one conversation with a coding agent; its transcript is translated here from the agent engine's format into the shapes the views render, so most changes of that format stop here.

A view subscribes to a value, which is read over HTTP and cached in module memory by `resource.ts`. Signals from the live streams, or announcements that a file changed, mark a value as outdated; it is read again if someone still watches it, and a failed re-read keeps the old value. A request unanswered for 15 seconds is sent again over a new connection. Values whose changes a view hears of itself, such as a thread's secret requests and the decisions taken for the owner in a session (`threadLists.ts`), are cached the same way and read again when the view asks. Deleting, renaming and moving a document go through `documentChanges.ts`, which sends the request, announces the affected files and reads the affected lists again. The lists of the agent factory, which runs coding agents in the background, cost the host a process per read: `factoryViews.ts` declares what each view reads of them, how long that read rests and which change notices outdate it, and after such a notice `factoryReads.ts` reads a list again only while a view of it is visible.

For threads, `threadChanges.ts` listens on the thread socket, which it follows only with host access, for which threads changed, and the list of sessions (`sessionRows.ts`) then reads those threads again. An open thread works differently: once the first view has opened it and the backend says its subscription stands, `liveThread.ts` reads the transcript, then applies the socket's events to it through `transcript.ts`, holds back events that arrive during a reload, and once the last view has closed keeps the state current for a while, for a few threads at most, before it drops it. The workspaces of watched threads (where a thread's code work happens) are polled by `threadWorkspace.ts` on one timer, which reads those due together in one request.

## Boundaries

- Views render the thread and transcript shapes defined here (`threadTypes.ts`), and also import other thread types from `src/frontend/lib/domain/threads.ts`
- A file change, move or deletion made by this page must be announced here, by the code that made it or by the disk file watcher, because the change feed's file events leave out this page's own writes
- Coding threads are created through here, not by a bare backend call, or the new thread's first view lacks its model until its first read; side questions and workbench chats start through other routes
- Views that keep showing a factory list read it through the hook `useFactoryRead`, which tells this directory whether they are visible; the factory's agent window reads the wave list once, without the hook

## Where to change

- Share a new backend value between views, or change when a list is read again or how a hung or failed read is repeated: `src/frontend/lib/client/state/resource.ts`, `src/frontend/lib/client/state/resources.ts`, `src/frontend/lib/client/state/threadLists.ts`
- Change what follows deleting, renaming or moving a document: `src/frontend/lib/client/state/documentChanges.ts`
- Change what a view reads of the agent factory, or how its reads are paced: `src/frontend/lib/client/state/factoryReads.ts`, `src/frontend/lib/client/state/factoryViews.ts`
- Show a new kind of agent output or event in the transcript: `src/frontend/lib/client/state/threadTypes.ts`, `src/frontend/lib/client/state/transcript.ts`
- Fix missing, doubled or late updates in an open thread: `src/frontend/lib/client/state/liveThread.ts`
- Change how often a thread's workspace is polled, or when the list of sessions reads changed threads again: `src/frontend/lib/client/state/sessionRows.ts`, `src/frontend/lib/client/state/threadChanges.ts`, `src/frontend/lib/client/state/threadWorkspace.ts`

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`brainstormReader.ts`](state/brainstormReader.ts.md) | Reads a repository's brainstorm in parts: everything live first, then an ended plan's part when a view asks for it. |
| [`documentChanges.ts`](state/documentChanges.ts.md)   | Deletes, renames and moves documents and updates open views and document lists to match. |
| [`factoryReads.ts`](state/factoryReads.ts.md)         | Shares the agent factory's lists of tasks, waves, plans and releases between views and keeps them current. |
| [`factoryViews.ts`](state/factoryViews.ts.md)         | Declares what each factory view reads: the action, its parameters, the rest between re-reads and the notice topics. |
| [`fileEvents.ts`](state/fileEvents.ts.md)             | Tells editors and lists when a file moved, changed, was deleted or is no longer open, on this or another device. |
| [`liveThread.ts`](state/liveThread.ts.md)             | Keeps one agent thread's transcript, status, notices and connection current for every view showing it. |
| [`resource.ts`](state/resource.ts.md)                 | The shared cache for a value read from the backend, so many views share one copy and one request. |
| [`resources.ts`](state/resources.ts.md)               | Holds the app-wide backend values (models, agents, projects, documents, mounts, chats) and keeps them current. |
| [`sessionRows.ts`](state/sessionRows.ts.md)           | Provides the rows of every agent session list, with status dots, unread marks, forks and search. |
| [`threadChanges.ts`](state/threadChanges.ts.md)       | Hears which threads changed, for the lists of sessions. |
| [`threadLists.ts`](state/threadLists.ts.md)           | Holds the shared lists around agent threads (engines, secret requests, decisions) and starts new threads. |
| [`threadTypes.ts`](state/threadTypes.ts.md)           | Defines the thread and transcript shapes every agent view renders, whichever engine runs the thread. |
| [`threadUsage.ts`](state/threadUsage.ts.md)           | Shares an agent thread's token and cost sums between views and adds each ended turn to them. |
| [`threadWorkspace.ts`](state/threadWorkspace.ts.md)   | Holds the browser's shared state of threads' work: workspaces, unmerged work, working subagents and reports. |
| [`transcript.ts`](state/transcript.ts.md)             | Turns the agent engine's items and events into the transcript the thread views show. |

## Imports from

- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/api/`](api.md)
- [`src/frontend/lib/client/http/`](http.md)
- [`src/frontend/lib/client/streams/`](streams.md)
- [`src/frontend/lib/domain/`](../domain.md)
- [`src/frontend/lib/factory-answers/`](../factory-answers.md)

## Imported by

- [`src/frontend/`](../../../frontend.md)
- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/api/`](api.md)
- [`src/frontend/lib/client/streams/`](streams.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveThreadState`](state/liveThread.ts.md#interface-LiveThreadState) | interface | ×21 | ×65 |  | `src/frontend/lib/client/state/liveThread.ts:27-42` |
| [`liveThread`](state/liveThread.ts.md#interface-liveThread) | function | ×17 | ×22 |  | `src/frontend/lib/client/state/liveThread.ts:89-96` |
| [`SessionRow`](state/sessionRows.ts.md#interface-SessionRow) | interface | ×14 | ×61 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:25-33` |
| [`FACTORY_VIEWS`](state/factoryViews.ts.md#interface-FACTORY_VIEWS) | constant | ×8 | ×14 |  | `src/frontend/lib/client/state/factoryViews.ts:40-72` |
| [`SessionStatus`](state/sessionRows.ts.md#interface-SessionStatus) | interface | ×7 | ×18 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:50-67` |
| [`Transcript`](state/threadTypes.ts.md#interface-Transcript) | interface | ×7 | ×10 |  | `src/frontend/lib/client/state/threadTypes.ts:16-23` |
| [`onFileMove`](state/fileEvents.ts.md#interface-onFileMove) | function | ×7 | ×8 | Call `listener` for every file moved on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:24-33` |
| [`projectDocumentsResource`](state/resources.ts.md#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:105-113` |
| [`refresh`](state/resource.ts.md#interface-refresh) | function | ×7 | ×7 | Invalidate `resource` and wait for the re-read of a held, subscribed value. A failed read keeps the value and rejects… | `src/frontend/lib/client/state/resource.ts:227-231` |
| [`factoryRead`](state/factoryReads.ts.md#interface-factoryRead) | function | ×6 | ×7 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:164-171` |
| [`projectsResource`](state/resources.ts.md#interface-projectsResource) | constant | ×6 | ×9 |  | `src/frontend/lib/client/state/resources.ts:99` |
| [`threadWorkspaceResource`](state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | constant | ×6 | ×14 | The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a… | `src/frontend/lib/client/state/threadWorkspace.ts:9-14` |
| [`announceFileChange`](state/fileEvents.ts.md#interface-announceFileChange) | function | ×4 | ×5 | Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events… | `src/frontend/lib/client/state/fileEvents.ts:36-38` |
| [`modelsResource`](state/resources.ts.md#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:48` |
| [`notesResource`](state/resources.ts.md#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:102` |
| [`onFileRemoval`](state/fileEvents.ts.md#interface-onFileRemoval) | function | ×4 | ×4 | Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:62-71` |
| [`readFactoryAnswer`](state/factoryReads.ts.md#interface-readFactoryAnswer) | function | ×4 | ×9 | The core's answer; one the parser rejects throws its problem line. | `src/frontend/lib/client/state/factoryReads.ts:51-58` |
| [`rootTreeKey`](state/resources.ts.md#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:119-120` |
| [`rootTreeResource`](state/resources.ts.md#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:123` |
| [`Resource`](state/resource.ts.md#interface-Resource) | interface | ×3 | ×11 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:6-22` |
| [`agentsResource`](state/resources.ts.md#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with, whose files the owner edits outside the app. | `src/frontend/lib/client/state/resources.ts:54` |
| [`architectureResource`](state/resources.ts.md#interface-architectureResource) | constant | ×3 | ×8 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:138-141` |
| [`claudeApiKeysResource`](state/resources.ts.md#interface-claudeApiKeysResource) | constant | ×3 | ×5 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:89` |
| [`markThreadRead`](state/sessionRows.ts.md#interface-markThreadRead) | function | ×3 | ×3 | Record that the user reads `threadId` now, e.g. while it is in view; shown at once and on all their devices. | `src/frontend/lib/client/state/sessionRows.ts:246-258` |
| [`pinSessionRow`](state/sessionRows.ts.md#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:263-278` |
| [`promptsResource`](state/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:57` |
| [`resourceFamily`](state/resource.ts.md#interface-resourceFamily) | function | ×3 | ×3 | Share `read`'s result per key, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:210-224` |
| [`subagentThreadsResource`](state/threadWorkspace.ts.md#interface-subagentThreadsResource) | constant | ×3 | ×4 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:79-82` |
| [`subscribeFactoryReads`](state/factoryReads.ts.md#interface-subscribeFactoryReads) | function | ×3 | ×4 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:185-188` |
| [`watchDocumentLists`](state/resources.ts.md#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the projects, the document lists, the file mounts, the chat histories, the models and the prompts current with… | `src/frontend/lib/client/state/resources.ts:229-301` |
| [`allDocumentsResource`](state/resources.ts.md#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:116` |
| [`archiveSessionRow`](state/sessionRows.ts.md#interface-archiveSessionRow) | function | ×2 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:293-299` |
| [`backendConfigResource`](state/resources.ts.md#interface-backendConfigResource) | constant | ×2 | ×3 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:26` |
| [`chatToolsResource`](state/resources.ts.md#interface-chatToolsResource) | constant | ×2 | ×3 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:46` |
| [`claudeAccountsResource`](state/resources.ts.md#interface-claudeAccountsResource) | constant | ×2 | ×4 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:86` |
| [`createThread`](state/threadLists.ts.md#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:20-24` |
| [`deleteDocument`](state/documentChanges.ts.md#interface-deleteDocument) | function | ×2 | ×2 | Delete `path` from project `scope` (the loose notes for ""). | `src/frontend/lib/client/state/documentChanges.ts:9-12` |
| [`deleteSessionRow`](state/sessionRows.ts.md#interface-deleteSessionRow) | function | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:301-305` |
| [`fileRootsEnabledResource`](state/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:66` |
| [`harnessesResource`](state/threadLists.ts.md#interface-harnessesResource) | constant | ×2 | ×3 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:11` |
| [`hostsResource`](state/resources.ts.md#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:97` |
| [`onChatChange`](state/resources.ts.md#interface-onChatChange) | function | ×2 | ×2 | Call `listener` with the history file of every chat another device wrote, moved away or deleted. Returns the… | `src/frontend/lib/client/state/resources.ts:209-214` |
| [`onResourcesReset`](state/resource.ts.md#interface-onResourcesReset) | function | ×2 | ×2 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:286-288` |
| [`piCatalogResource`](state/resources.ts.md#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:51` |
| [`refreshProviderUsage`](state/resources.ts.md#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:92-94` |
| [`refreshRootTree`](state/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:169-171` |
| [`renameDocument`](state/documentChanges.ts.md#interface-renameDocument) | function | ×2 | ×2 | Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. | `src/frontend/lib/client/state/documentChanges.ts:15-25` |
| [`revalidateMounts`](state/resources.ts.md#interface-revalidateMounts) | function | ×2 | ×4 | Read every loaded mount tree and every mount's loaded worktrees again. | `src/frontend/lib/client/state/resources.ts:192-194` |
| [`searchSessionThreads`](state/sessionRows.ts.md#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:321-324` |
| [`sessionRowsResource`](state/sessionRows.ts.md#interface-sessionRowsResource) | constant | ×2 | ×3 | The rows of every session, newest first. A change re-reads the changed threads only. | `src/frontend/lib/client/state/sessionRows.ts:167` |
| [`sessionStatus`](state/sessionRows.ts.md#interface-sessionStatus) | function | ×2 | ×2 | The dot of `row`. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:116-128` |
| [`unmergedThreadsResource`](state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:73-76` |
| [`watchThreadWorkspace`](state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | function | ×2 | ×2 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:171-185` |
| [`FactoryReadAction`](state/factoryReads.ts.md#interface-FactoryReadAction) | type | ×1 | ×1 |  | `src/frontend/lib/client/state/factoryReads.ts:17` |
| [`FactoryReadAnswers`](state/factoryReads.ts.md#interface-FactoryReadAnswers) | type | ×1 | ×2 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:15` |
| [`FactoryViewRead`](state/factoryViews.ts.md#interface-FactoryViewRead) | interface | ×1 | ×1 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:22-29` |
| [`FactoryWork`](state/sessionRows.ts.md#interface-FactoryWork) | interface | ×1 | ×8 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:44-47` |
| [`HUNG_REQUEST_MS`](state/resource.ts.md#interface-HUNG_REQUEST_MS) | constant | ×1 | ×1 | How long a request may go unanswered before it counts as hanging on a dead connection. | `src/frontend/lib/client/state/resource.ts:47` |
| [`IDLE_SESSION_STATUS`](state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:69` |
| [`LiveNotice`](state/liveThread.ts.md#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:20-25` |
| [`LiveThread`](state/liveThread.ts.md#interface-LiveThread) | interface | ×1 | ×3 |  | `src/frontend/lib/client/state/liveThread.ts:44-54` |
| [`ResourceFamily`](state/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×5 | One resource per key, created on first use. | `src/frontend/lib/client/state/resource.ts:203-207` |
| [`SESSION_WAVE_PARTS`](state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:16` |
| [`SessionNode`](state/sessionRows.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:35-38` |
| [`WorkspaceJob`](state/sessionRows.ts.md#interface-WorkspaceJob) | type | ×1 | ×1 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:41` |
| [`announceFileClosed`](state/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:74-76` |
| [`cacheHitRateOf`](state/threadUsage.ts.md#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:53-56` |
| [`createResource`](state/resource.ts.md#interface-createResource) | function | ×1 | ×1 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:59-200` |
| [`decidedResource`](state/threadLists.ts.md#interface-decidedResource) | constant | ×1 | ×1 | The decisions taken for the owner by the session they were taken in, newest first. | `src/frontend/lib/client/state/threadLists.ts:17` |
| [`forgetProjectDocuments`](state/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:163-166` |
| [`heldFactoryAnswers`](state/factoryReads.ts.md#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:179-182` |
| [`historiesResource`](state/resources.ts.md#interface-historiesResource) | constant | ×1 | ×2 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:144-147` |
| [`holdsUnmergedWork`](state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer… | `src/frontend/lib/client/state/threadWorkspace.ts:100-110` |
| [`loadBackendConfigAtStart`](state/resources.ts.md#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not… | `src/frontend/lib/client/state/resources.ts:37-43` |
| [`loadWithRetries`](state/resource.ts.md#interface-loadWithRetries) | function | ×1 | ×1 | Run the time-limited `load` until it succeeds, again after each failure for which `isRetryDue`. Rejects once `signal`… | `src/frontend/lib/client/state/resource.ts:269-283` |
| [`moveDocument`](state/documentChanges.ts.md#interface-moveDocument) | function | ×1 | ×1 | Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. | `src/frontend/lib/client/state/documentChanges.ts:28-32` |
| [`moveDocumentToFolder`](state/documentChanges.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. | `src/frontend/lib/client/state/documentChanges.ts:35-40` |
| [`observeSessionThreads`](state/sessionRows.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:221-233` |
| [`onFileChange`](state/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:41-54` |
| [`onFileClosed`](state/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the… | `src/frontend/lib/client/state/fileEvents.ts:79-82` |
| [`pluginsResource`](state/resources.ts.md#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:63` |
| [`previewModelsResource`](state/resources.ts.md#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:29` |
| [`providerUsageResource`](state/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:83` |
| [`readSessionTranscript`](state/sessionRows.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it… | `src/frontend/lib/client/state/sessionRows.ts:308-318` |
| [`readWorkspaceBeforeRemoval`](state/threadWorkspace.ts.md#interface-readWorkspaceBeforeRemoval) | function | ×1 | ×1 | The thread's workspace, read anew within the same limit; null without one and after a failed or slow read. | `src/frontend/lib/client/state/threadWorkspace.ts:113-116` |
| [`reasoningLevelsResource`](state/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:60` |
| [`refreshDocumentLists`](state/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:158-160` |
| [`refreshProjectDocuments`](state/resources.ts.md#interface-refreshProjectDocuments) | function | ×1 | ×6 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:150-152` |
| [`refreshShownFactoryReads`](state/factoryReads.ts.md#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:174-176` |
| [`renameSessionRow`](state/sessionRows.ts.md#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:281-284` |
| [`resetResources`](state/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:291-294` |
| [`retryWhenStale`](state/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:239-244` |
| [`revalidateCheckout`](state/resources.ts.md#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:186-189` |
| [`revalidateOnActivation`](state/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what can change without a change event, for a tab that comes to the front: project lists and architectures… | `src/frontend/lib/client/state/resources.ts:177-183` |
| [`sessionForest`](state/sessionRows.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:96-107` |
| [`subagentReportResource`](state/threadWorkspace.ts.md#interface-subagentReportResource) | constant | ×1 | ×1 | The whole report of a completed subagent, by `&lt;thread id>/&lt;subagent id>`. | `src/frontend/lib/client/state/threadWorkspace.ts:91-94` |
| [`templateSetsResource`](state/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:135` |
| [`threadOfSession`](state/sessionRows.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:236-240` |
| [`threadSecretsResource`](state/threadLists.ts.md#interface-threadSecretsResource) | constant | ×1 | ×1 | The open secret requests by thread. Changes are announced by the thread socket's `onSecretsChanged`. | `src/frontend/lib/client/state/threadLists.ts:14` |
| [`threadSubagentsResource`](state/threadWorkspace.ts.md#interface-threadSubagentsResource) | constant | ×1 | ×1 | The subagents each thread started, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:85-88` |
| [`threadUsageResource`](state/threadUsage.ts.md#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:19-21` |
| [`watchSessionRows`](state/sessionRows.ts.md#interface-watchSessionRows) | function | ×1 | ×1 | Keep the session rows live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:208-218` |
| [`worktreesKey`](state/resources.ts.md#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:126` |
| [`worktreesResource`](state/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:129-132` |

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:27-42` · interface · ×21 files · ×65 uses

```ts
export interface LiveThreadState
```

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:89-96` · function · ×17 files · ×22 uses

```ts
export function liveThread(threadId: string): LiveThread
```

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:25-33` · interface · ×14 files · ×61 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:40-72` · constant · ×8 files · ×14 uses

```ts
export const FACTORY_VIEWS
```

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:50-67` · interface · ×7 files · ×18 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:16-23` · interface · ×7 files · ×10 uses

```ts
export interface Transcript
```

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:24-33` · function · ×7 files · ×8 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved on any device. Returns the unsubscribe.

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:105-113` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`refresh`** · `src/frontend/lib/client/state/resource.ts:227-231` · function · ×7 files · ×7 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

Invalidate `resource` and wait for the re-read of a held, subscribed value. A failed read keeps the value and rejects nothing.

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:164-171` · function · ×6 files · ×7 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:99` · constant · ×6 files · ×9 uses

```ts
export const projectsResource
```

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:9-14` · constant · ×6 files · ×14 uses

```ts
export const threadWorkspaceResource: ResourceFamily<ThreadWorkspaceState>
```

The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a request.

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:36-38` · function · ×4 files · ×5 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events never come back.

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:48` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:102` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:62-71` · function · ×4 files · ×4 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe.

**`readFactoryAnswer`** · `src/frontend/lib/client/state/factoryReads.ts:51-58` · function · ×4 files · ×9 uses

```ts
export async function readFactoryAnswer<A extends FactoryAnswerAction>(action: A, params: Readonly<Record<string, unknown>>): Promise<FactoryAnswers[A]>
```

The core's answer; one the parser rejects throws its problem line.

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:119-120` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:123` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

**`Resource`** · `src/frontend/lib/client/state/resource.ts:6-22` · interface · ×3 files · ×11 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:54` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with, whose files the owner edits outside the app.

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:138-141` · constant · ×3 files · ×8 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:89` · constant · ×3 files · ×5 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:246-258` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Record that the user reads `threadId` now, e.g. while it is in view; shown at once and on all their devices.

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:263-278` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:57` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:210-224` · function · ×3 files · ×3 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

Share `read`'s result per key, e.g. the reasoning levels of each model.

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:79-82` · constant · ×3 files · ×4 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:185-188` · function · ×3 files · ×4 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:229-301` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the projects, the document lists, the file mounts, the chat histories, the models and the prompts current with changes made on any device, this one included. Returns the stop.

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:116` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:293-299` · function · ×2 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:26` · constant · ×2 files · ×3 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:46` · constant · ×2 files · ×3 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:86` · constant · ×2 files · ×4 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:20-24` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`deleteDocument`** · `src/frontend/lib/client/state/documentChanges.ts:9-12` · function · ×2 files · ×2 uses

```ts
export async function deleteDocument(scope: string, path: string): Promise<void>
```

Delete `path` from project `scope` (the loose notes for "").

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:301-305` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:66` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:11` · constant · ×2 files · ×3 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:97` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

**`onChatChange`** · `src/frontend/lib/client/state/resources.ts:209-214` · function · ×2 files · ×2 uses

```ts
export function onChatChange(listener: (historyFile: string) => void): () => void
```

Call `listener` with the history file of every chat another device wrote, moved away or deleted. Returns the unsubscribe.

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:286-288` · function · ×2 files · ×2 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:51` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:92-94` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:169-171` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`renameDocument`** · `src/frontend/lib/client/state/documentChanges.ts:15-25` · function · ×2 files · ×2 uses

```ts
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument>
```

Rename `path` of project `scope` (a note when empty) and resolve with the renamed document.

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:192-194` · function · ×2 files · ×4 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again.

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:321-324` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

**`sessionRowsResource`** · `src/frontend/lib/client/state/sessionRows.ts:167` · constant · ×2 files · ×3 uses

```ts
export const sessionRowsResource
```

The rows of every session, newest first. A change re-reads the changed threads only.

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:116-128` · function · ×2 files · ×2 uses

```ts
export function sessionStatus(row: SessionRow): SessionStatus
```

The dot of `row`. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

**`unmergedThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:73-76` · constant · ×2 files · ×4 uses

```ts
export const unmergedThreadsResource
```

The ids of the threads whose workspace holds work not merged yet, also once its worktree was released.

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:171-185` · function · ×2 files · ×2 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:17` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAction
```

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:15` · type · ×1 files · ×2 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:22-29` · interface · ×1 files · ×1 uses

```ts
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction>
```

One read a view declares in `FACTORY_VIEWS`.

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:44-47` · interface · ×1 files · ×8 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

**`HUNG_REQUEST_MS`** · `src/frontend/lib/client/state/resource.ts:47` · constant · ×1 files · ×1 uses

```ts
export const HUNG_REQUEST_MS
```

How long a request may go unanswered before it counts as hanging on a dead connection.

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:69` · constant · ×1 files · ×1 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:20-25` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:44-54` · interface · ×1 files · ×3 uses

```ts
export interface LiveThread
```

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:203-207` · interface · ×1 files · ×5 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use.

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/state/factoryViews.ts:16` · constant · ×1 files · ×1 uses

```ts
export const SESSION_WAVE_PARTS
```

The parts of `waves.list` a session's readers show.

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:35-38` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:41` · type · ×1 files · ×1 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

**`createResource`** · `src/frontend/lib/client/state/resource.ts:59-200` · function · ×1 files · ×1 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

**`decidedResource`** · `src/frontend/lib/client/state/threadLists.ts:17` · constant · ×1 files · ×1 uses

```ts
export const decidedResource
```

The decisions taken for the owner by the session they were taken in, newest first.

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:163-166` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:179-182` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:144-147` · constant · ×1 files · ×2 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:100-110` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one.

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:37-43` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not
repeated. Returns the stop.

**`loadWithRetries`** · `src/frontend/lib/client/state/resource.ts:269-283` · function · ×1 files · ×1 uses

```ts
export async function loadWithRetries<T>(
  load: (signal: AbortSignal) => Promise<T>,
  signal: AbortSignal,
  isRetryDue: (cause: unknown, failureCount: number) => boolean,
): Promise<T>
```

Run the time-limited `load` until it succeeds, again after each failure for which `isRetryDue`. Rejects once `signal` aborts.

**`moveDocument`** · `src/frontend/lib/client/state/documentChanges.ts:28-32` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromScope: string, toScope: string): Promise<void>
```

Move `path` from project `fromScope` into project `toScope`, "" being the loose notes.

**`moveDocumentToFolder`** · `src/frontend/lib/client/state/documentChanges.ts:35-40` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<void>
```

Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file.

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:221-233` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

**`onFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:41-54` · function · ×1 files · ×1 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe.

**`onFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the unsubscribe.

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:63` · constant · ×1 files · ×2 uses

```ts
export const pluginsResource
```

The plugins of every project that has one, by project slug; their folders change without an event.

**`previewModelsResource`** · `src/frontend/lib/client/state/resources.ts:29` · constant · ×1 files · ×2 uses

```ts
export const previewModelsResource
```

What a preview's model calls run on, null outside a preview.

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:83` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:308-318` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it once the page reaches the thread's start.

**`readWorkspaceBeforeRemoval`** · `src/frontend/lib/client/state/threadWorkspace.ts:113-116` · function · ×1 files · ×1 uses

```ts
export async function readWorkspaceBeforeRemoval(threadId: string): Promise<ThreadWorkspace | null>
```

The thread's workspace, read anew within the same limit; null without one and after a failed or slow read.

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:60` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:158-160` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:150-152` · function · ×1 files · ×6 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:174-176` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:281-284` · function · ×1 files · ×1 uses

```ts
export async function renameSessionRow(row: SessionRow, title: string): Promise<void>
```

Names the session, also in Pi's terminal.

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:291-294` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every value and read in progress without notifying, so one test's values never reach the next.

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:239-244` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:186-189` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:177-183` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what can change without a change event, for a tab that comes to the front: project lists and architectures
that show files on disk, plugins, and every value whose latest re-read failed.

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:96-107` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`subagentReportResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:91-94` · constant · ×1 files · ×1 uses

```ts
export const subagentReportResource
```

The whole report of a completed subagent, by `<thread id>/<subagent id>`.

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:135` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:236-240` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed, e.g. for a factory agent's session.

**`threadSecretsResource`** · `src/frontend/lib/client/state/threadLists.ts:14` · constant · ×1 files · ×1 uses

```ts
export const threadSecretsResource
```

The open secret requests by thread. Changes are announced by the thread socket's `onSecretsChanged`.

**`threadSubagentsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:85-88` · constant · ×1 files · ×1 uses

```ts
export const threadSubagentsResource
```

The subagents each thread started, by its id.

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:208-218` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep the session rows live while anything watches; returns the stop.

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:126` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:129-132` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.
