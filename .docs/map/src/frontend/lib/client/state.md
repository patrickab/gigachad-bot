# `src/frontend/lib/client/state`

Shared in-browser copies of backend data, such as projects, documents and agent threads, kept current for all views.

Many views show the same values at once: the sidebar, pickers, tabs and open threads. They share one copy and one request here, so a change made in one place shows in all of them. An agent thread is one conversation with a coding agent; its transcript is translated here from the agent engine's format into the shapes the views render, so most changes of that format stop here.

A view subscribes to a value, which is read over HTTP and cached in module memory by `resource.ts`. Signals from the live streams, or announcements that a file changed, mark a value as outdated; it is read again if someone still watches it, and a failed re-read keeps the old value. Deleting, renaming and moving a document go through `documentChanges.ts`, which sends the request, announces the affected files and reads the affected lists again. The lists of the agent factory, which runs coding agents in the background, cost the host a process per read: `factoryViews.ts` declares what each view reads of them, how long that read rests and which change notices outdate it, and after such a notice `factoryReads.ts` reads a list again only while a view of it is visible.

For threads, `threadChanges.ts` hears over the thread socket, which it follows only with host access, which threads changed; this outdates the list of sessions and paces the re-reads of values such as the sessions' briefings (their newest reports). An open thread works differently: once the first view has opened it and the backend says its subscription stands, `liveThread.ts` reads the transcript, then applies the socket's events to it through `transcript.ts`, holds back events that arrive during a reload, and once the last view has closed keeps the state current for a while, for a few threads at most, before it drops it. A thread's code workspace has no change event, so `threadWorkspace.ts` polls the watched ones on one timer and reads those due together in one request.

## Boundaries

- Views render the thread and transcript shapes defined here (`threadTypes.ts`), and also import other thread types from `src/frontend/lib/domain/threads.ts`
- A file change, move or deletion made on this device must be announced here, by the code that made it or by the disk file watcher, because the change feed's file events leave out this device's own writes
- Coding threads are created through here, not by a bare backend call, or the new thread's first view lacks its model until its first read; side questions and workbench chats start through other routes
- Views that keep showing a factory list read it through the hook `useFactoryRead`, which tells this directory whether they are visible; the factory's agent window reads the wave list once, without the hook

## Where to change

- Share a new backend value between views, or change when a list is read again: `src/frontend/lib/client/state/resources.ts`
- Change what follows deleting, renaming or moving a document: `src/frontend/lib/client/state/documentChanges.ts`
- Change what a view reads of the agent factory, or how its reads are paced: `src/frontend/lib/client/state/factoryReads.ts`, `src/frontend/lib/client/state/factoryViews.ts`
- Show a new kind of agent output or event in the transcript: `src/frontend/lib/client/state/threadTypes.ts`, `src/frontend/lib/client/state/transcript.ts`
- Fix missing, doubled or late updates in an open thread: `src/frontend/lib/client/state/liveThread.ts`
- Change how often values that no stream carries, such as a thread's workspace or briefing, are read again: `src/frontend/lib/client/state/threadChanges.ts`, `src/frontend/lib/client/state/threadWorkspace.ts`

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
| [`threadChanges.ts`](state/threadChanges.ts.md)       | Keeps values current that change with a thread: hears which threads changed and paces the reads this causes, among them… |
| [`threadLists.ts`](state/threadLists.ts.md)           | Shares the catalogue of agent engines and their models with all views, and starts or forks agent threads. |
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
| [`LiveThreadState`](state/liveThread.ts.md#interface-LiveThreadState) | interface | ×20 | ×68 |  | `src/frontend/lib/client/state/liveThread.ts:26-41` |
| [`liveThread`](state/liveThread.ts.md#interface-liveThread) | function | ×17 | ×22 |  | `src/frontend/lib/client/state/liveThread.ts:85-92` |
| [`SessionRow`](state/sessionRows.ts.md#interface-SessionRow) | interface | ×12 | ×54 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:24-32` |
| [`FACTORY_VIEWS`](state/factoryViews.ts.md#interface-FACTORY_VIEWS) | constant | ×7 | ×12 |  | `src/frontend/lib/client/state/factoryViews.ts:38-67` |
| [`Transcript`](state/threadTypes.ts.md#interface-Transcript) | interface | ×7 | ×10 |  | `src/frontend/lib/client/state/threadTypes.ts:16-23` |
| [`projectDocumentsResource`](state/resources.ts.md#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:128-136` |
| [`refresh`](state/resource.ts.md#interface-refresh) | function | ×7 | ×7 | Invalidate `resource` and wait for the re-read of a subscribed value. A failed read keeps the value and rejects nothing. | `src/frontend/lib/client/state/resource.ts:208-212` |
| [`SessionStatus`](state/sessionRows.ts.md#interface-SessionStatus) | interface | ×6 | ×17 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:49-66` |
| [`factoryRead`](state/factoryReads.ts.md#interface-factoryRead) | function | ×6 | ×6 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:178-185` |
| [`onFileMove`](state/fileEvents.ts.md#interface-onFileMove) | function | ×6 | ×7 | Call `listener` for every file moved on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:23-32` |
| [`projectsResource`](state/resources.ts.md#interface-projectsResource) | constant | ×6 | ×9 |  | `src/frontend/lib/client/state/resources.ts:122` |
| [`briefingsResource`](state/threadWorkspace.ts.md#interface-briefingsResource) | constant | ×5 | ×5 | The last report of each thread that has one, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:97-100` |
| [`threadWorkspaceResource`](state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | constant | ×5 | ×10 | The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a… | `src/frontend/lib/client/state/threadWorkspace.ts:9-14` |
| [`announceFileChange`](state/fileEvents.ts.md#interface-announceFileChange) | function | ×4 | ×5 | Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events… | `src/frontend/lib/client/state/fileEvents.ts:35-37` |
| [`modelsResource`](state/resources.ts.md#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:71` |
| [`notesResource`](state/resources.ts.md#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:125` |
| [`rootTreeKey`](state/resources.ts.md#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:142-143` |
| [`rootTreeResource`](state/resources.ts.md#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:146` |
| [`agentsResource`](state/resources.ts.md#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with, whose files the owner edits outside the app. | `src/frontend/lib/client/state/resources.ts:77` |
| [`architectureResource`](state/resources.ts.md#interface-architectureResource) | constant | ×3 | ×8 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:161-164` |
| [`archiveSessionRow`](state/sessionRows.ts.md#interface-archiveSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:335-341` |
| [`claudeApiKeysResource`](state/resources.ts.md#interface-claudeApiKeysResource) | constant | ×3 | ×5 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:112` |
| [`markThreadRead`](state/sessionRows.ts.md#interface-markThreadRead) | function | ×3 | ×3 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:169-174` |
| [`onFileRemoval`](state/fileEvents.ts.md#interface-onFileRemoval) | function | ×3 | ×3 | Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:61-70` |
| [`pinSessionRow`](state/sessionRows.ts.md#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:305-320` |
| [`promptsResource`](state/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:80` |
| [`resourceFamily`](state/resource.ts.md#interface-resourceFamily) | function | ×3 | ×3 | Share `read`'s result per key, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:191-205` |
| [`watchDocumentLists`](state/resources.ts.md#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the projects, the document lists, the file mounts and the chat histories current with changes made on any device,… | `src/frontend/lib/client/state/resources.ts:244-310` |
| [`IDLE_SESSION_STATUS`](state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | constant | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:68` |
| [`Resource`](state/resource.ts.md#interface-Resource) | interface | ×2 | ×8 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:4-19` |
| [`WorkspaceJob`](state/sessionRows.ts.md#interface-WorkspaceJob) | type | ×2 | ×2 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:40` |
| [`allDocumentsResource`](state/resources.ts.md#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:139` |
| [`claudeAccountsResource`](state/resources.ts.md#interface-claudeAccountsResource) | constant | ×2 | ×4 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:109` |
| [`createThread`](state/threadLists.ts.md#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:11-15` |
| [`currentReadMarks`](state/sessionRows.ts.md#interface-currentReadMarks) | function | ×2 | ×3 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:146-149` |
| [`deleteDocument`](state/documentChanges.ts.md#interface-deleteDocument) | function | ×2 | ×2 | Delete `path` from project `scope` (the loose notes for ""). | `src/frontend/lib/client/state/documentChanges.ts:9-12` |
| [`deleteSessionRow`](state/sessionRows.ts.md#interface-deleteSessionRow) | function | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:343-347` |
| [`fileRootsEnabledResource`](state/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:89` |
| [`harnessesResource`](state/threadLists.ts.md#interface-harnessesResource) | constant | ×2 | ×3 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:8` |
| [`hostsResource`](state/resources.ts.md#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:120` |
| [`onResourcesReset`](state/resource.ts.md#interface-onResourcesReset) | function | ×2 | ×2 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:228-230` |
| [`piCatalogResource`](state/resources.ts.md#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:74` |
| [`refreshProviderUsage`](state/resources.ts.md#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:115-117` |
| [`refreshRootTree`](state/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:192-194` |
| [`renameDocument`](state/documentChanges.ts.md#interface-renameDocument) | function | ×2 | ×2 | Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. | `src/frontend/lib/client/state/documentChanges.ts:15-25` |
| [`revalidateMounts`](state/resources.ts.md#interface-revalidateMounts) | function | ×2 | ×4 | Read every loaded mount tree and every mount's loaded worktrees again. | `src/frontend/lib/client/state/resources.ts:215-217` |
| [`searchSessionThreads`](state/sessionRows.ts.md#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:363-366` |
| [`sessionRowsResource`](state/sessionRows.ts.md#interface-sessionRowsResource) | constant | ×2 | ×3 | The rows of every session, newest first. A change re-reads the changed threads only. | `src/frontend/lib/client/state/sessionRows.ts:233` |
| [`sessionStatus`](state/sessionRows.ts.md#interface-sessionStatus) | function | ×2 | ×3 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:115-126` |
| [`subagentThreadsResource`](state/threadWorkspace.ts.md#interface-subagentThreadsResource) | constant | ×2 | ×3 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:79-82` |
| [`subscribeFactoryReads`](state/factoryReads.ts.md#interface-subscribeFactoryReads) | function | ×2 | ×3 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:199-202` |
| [`unmergedThreadsResource`](state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:73-76` |
| [`Dialog`](state/threadTypes.ts.md#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: an extension dialog (select, confirm, input). | `src/frontend/lib/client/state/threadTypes.ts:14` |
| [`FactoryReadAction`](state/factoryReads.ts.md#interface-FactoryReadAction) | type | ×1 | ×1 |  | `src/frontend/lib/client/state/factoryReads.ts:16` |
| [`FactoryReadAnswers`](state/factoryReads.ts.md#interface-FactoryReadAnswers) | type | ×1 | ×2 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:14` |
| [`FactoryViewRead`](state/factoryViews.ts.md#interface-FactoryViewRead) | interface | ×1 | ×1 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:20-27` |
| [`FactoryWork`](state/sessionRows.ts.md#interface-FactoryWork) | interface | ×1 | ×7 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:43-46` |
| [`FileMove`](state/fileEvents.ts.md#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/client/state/fileEvents.ts:5-8` |
| [`LiveNotice`](state/liveThread.ts.md#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:19-24` |
| [`LiveThread`](state/liveThread.ts.md#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:43-53` |
| [`ResourceFamily`](state/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×5 | One resource per key, created on first use. | `src/frontend/lib/client/state/resource.ts:184-188` |
| [`SESSION_WAVE_PARTS`](state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:15` |
| [`SessionNode`](state/sessionRows.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:34-37` |
| [`announceFileClosed`](state/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:73-75` |
| [`backendConfigResource`](state/resources.ts.md#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:26` |
| [`cacheHitRateOf`](state/threadUsage.ts.md#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:53-56` |
| [`chatToolsResource`](state/resources.ts.md#interface-chatToolsResource) | constant | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:69` |
| [`createResource`](state/resource.ts.md#interface-createResource) | function | ×1 | ×1 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:50-181` |
| [`forgetProjectDocuments`](state/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:186-189` |
| [`heldFactoryAnswers`](state/factoryReads.ts.md#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:193-196` |
| [`historiesResource`](state/resources.ts.md#interface-historiesResource) | constant | ×1 | ×2 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:167-170` |
| [`holdsUnmergedWork`](state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer… | `src/frontend/lib/client/state/threadWorkspace.ts:106-109` |
| [`loadBackendConfigAtStart`](state/resources.ts.md#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not… | `src/frontend/lib/client/state/resources.ts:37-66` |
| [`moveDocument`](state/documentChanges.ts.md#interface-moveDocument) | function | ×1 | ×1 | Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. | `src/frontend/lib/client/state/documentChanges.ts:28-32` |
| [`moveDocumentToFolder`](state/documentChanges.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. | `src/frontend/lib/client/state/documentChanges.ts:35-40` |
| [`observeSessionThreads`](state/sessionRows.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:281-293` |
| [`onFileChange`](state/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:40-53` |
| [`onFileClosed`](state/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the… | `src/frontend/lib/client/state/fileEvents.ts:78-81` |
| [`pluginsResource`](state/resources.ts.md#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:86` |
| [`previewModelsResource`](state/resources.ts.md#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:29` |
| [`providerUsageResource`](state/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:106` |
| [`readOnThreadChanges`](state/threadChanges.ts.md#interface-readOnThreadChanges) | function | ×1 | ×1 | Run `read` now, after changes of threads, when some may have gone unheard, and again after a rejection; never twice at… | `src/frontend/lib/client/state/threadChanges.ts:44-52` |
| [`readSessionTranscript`](state/sessionRows.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it… | `src/frontend/lib/client/state/sessionRows.ts:350-360` |
| [`reasoningLevelsResource`](state/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:83` |
| [`refreshDocumentLists`](state/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:181-183` |
| [`refreshProjectDocuments`](state/resources.ts.md#interface-refreshProjectDocuments) | function | ×1 | ×6 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:173-175` |
| [`refreshShownFactoryReads`](state/factoryReads.ts.md#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:188-190` |
| [`renameSessionRow`](state/sessionRows.ts.md#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:323-326` |
| [`resetResources`](state/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:233-236` |
| [`retryWhenStale`](state/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:220-225` |
| [`revalidateCheckout`](state/resources.ts.md#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:209-212` |
| [`revalidateOnActivation`](state/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what can change without a change event, for a tab that comes to the front: project lists and architectures… | `src/frontend/lib/client/state/resources.ts:200-206` |
| [`sessionForest`](state/sessionRows.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:95-106` |
| [`subagentReportResource`](state/threadWorkspace.ts.md#interface-subagentReportResource) | constant | ×1 | ×1 | The whole report of a completed subagent, by `&lt;thread id>/&lt;subagent id>`. | `src/frontend/lib/client/state/threadWorkspace.ts:91-94` |
| [`subscribeReadMarks`](state/sessionRows.ts.md#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:184-193` |
| [`templateSetsResource`](state/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:158` |
| [`threadOfSession`](state/sessionRows.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:296-300` |
| [`threadSubagentsResource`](state/threadWorkspace.ts.md#interface-threadSubagentsResource) | constant | ×1 | ×1 | The subagents each thread started, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:85-88` |
| [`threadUsageResource`](state/threadUsage.ts.md#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:19-21` |
| [`watchBriefings`](state/threadChanges.ts.md#interface-watchBriefings) | function | ×1 | ×1 | Read the briefings now and keep them current while anything watches; the watcher subscribes to `briefingsResource`.… | `src/frontend/lib/client/state/threadChanges.ts:66-76` |
| [`watchSessionRows`](state/sessionRows.ts.md#interface-watchSessionRows) | function | ×1 | ×1 | Keep the session rows live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:268-278` |
| [`watchThreadWorkspace`](state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:164-178` |
| [`worktreesKey`](state/resources.ts.md#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:149` |
| [`worktreesResource`](state/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:152-155` |

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:26-41` · interface · ×20 files · ×68 uses

```ts
export interface LiveThreadState
```

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:85-92` · function · ×17 files · ×22 uses

```ts
export function liveThread(threadId: string): LiveThread
```

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:24-32` · interface · ×12 files · ×54 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:38-67` · constant · ×7 files · ×12 uses

```ts
export const FACTORY_VIEWS
```

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:16-23` · interface · ×7 files · ×10 uses

```ts
export interface Transcript
```

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:128-136` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`refresh`** · `src/frontend/lib/client/state/resource.ts:208-212` · function · ×7 files · ×7 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

Invalidate `resource` and wait for the re-read of a subscribed value. A failed read keeps the value and rejects nothing.

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:49-66` · interface · ×6 files · ×17 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:178-185` · function · ×6 files · ×6 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:23-32` · function · ×6 files · ×7 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved on any device. Returns the unsubscribe.

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:122` · constant · ×6 files · ×9 uses

```ts
export const projectsResource
```

**`briefingsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:97-100` · constant · ×5 files · ×5 uses

```ts
export const briefingsResource
```

The last report of each thread that has one, by its id.

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:9-14` · constant · ×5 files · ×10 uses

```ts
export const threadWorkspaceResource: ResourceFamily<ThreadWorkspaceState>
```

The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a request.

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:35-37` · function · ×4 files · ×5 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events never come back.

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:71` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:125` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:142-143` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:146` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:77` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with, whose files the owner edits outside the app.

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:161-164` · constant · ×3 files · ×8 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:335-341` · function · ×3 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:112` · constant · ×3 files · ×5 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:169-174` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:61-70` · function · ×3 files · ×3 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe.

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:305-320` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:80` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:191-205` · function · ×3 files · ×3 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

Share `read`'s result per key, e.g. the reasoning levels of each model.

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:244-310` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the projects, the document lists, the file mounts and the chat histories current with changes made on any device, this one included. Returns the stop.

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:68` · constant · ×2 files · ×2 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

**`Resource`** · `src/frontend/lib/client/state/resource.ts:4-19` · interface · ×2 files · ×8 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:40` · type · ×2 files · ×2 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:139` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:109` · constant · ×2 files · ×4 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:11-15` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:146-149` · function · ×2 files · ×3 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

**`deleteDocument`** · `src/frontend/lib/client/state/documentChanges.ts:9-12` · function · ×2 files · ×2 uses

```ts
export async function deleteDocument(scope: string, path: string): Promise<void>
```

Delete `path` from project `scope` (the loose notes for "").

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:343-347` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:89` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:8` · constant · ×2 files · ×3 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:120` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:228-230` · function · ×2 files · ×2 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:74` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:115-117` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:192-194` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`renameDocument`** · `src/frontend/lib/client/state/documentChanges.ts:15-25` · function · ×2 files · ×2 uses

```ts
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument>
```

Rename `path` of project `scope` (a note when empty) and resolve with the renamed document.

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:215-217` · function · ×2 files · ×4 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again.

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:363-366` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

**`sessionRowsResource`** · `src/frontend/lib/client/state/sessionRows.ts:233` · constant · ×2 files · ×3 uses

```ts
export const sessionRowsResource
```

The rows of every session, newest first. A change re-reads the changed threads only.

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:115-126` · function · ×2 files · ×3 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:79-82` · constant · ×2 files · ×3 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:199-202` · function · ×2 files · ×3 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

**`unmergedThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:73-76` · constant · ×2 files · ×4 uses

```ts
export const unmergedThreadsResource
```

The ids of the threads whose workspace holds work not merged yet, also once its worktree was released.

**`Dialog`** · `src/frontend/lib/client/state/threadTypes.ts:14` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: an extension dialog (select, confirm, input).

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:16` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAction
```

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:14` · type · ×1 files · ×2 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:20-27` · interface · ×1 files · ×1 uses

```ts
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction>
```

One read a view declares in `FACTORY_VIEWS`.

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:43-46` · interface · ×1 files · ×7 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

**`FileMove`** · `src/frontend/lib/client/state/fileEvents.ts:5-8` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:19-24` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:43-53` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:184-188` · interface · ×1 files · ×5 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use.

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/state/factoryViews.ts:15` · constant · ×1 files · ×1 uses

```ts
export const SESSION_WAVE_PARTS
```

The parts of `waves.list` a session's readers show.

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:34-37` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:26` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:69` · constant · ×1 files · ×1 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

**`createResource`** · `src/frontend/lib/client/state/resource.ts:50-181` · function · ×1 files · ×1 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:186-189` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:193-196` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:167-170` · constant · ×1 files · ×2 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:106-109` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one.

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:37-66` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not
repeated. Returns the stop.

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

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:281-293` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

**`onFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:40-53` · function · ×1 files · ×1 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe.

**`onFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:78-81` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the unsubscribe.

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:86` · constant · ×1 files · ×2 uses

```ts
export const pluginsResource
```

The plugins of every project that has one, by project slug; their folders change without an event.

**`previewModelsResource`** · `src/frontend/lib/client/state/resources.ts:29` · constant · ×1 files · ×2 uses

```ts
export const previewModelsResource
```

What a preview's model calls run on, null outside a preview.

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:106` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`readOnThreadChanges`** · `src/frontend/lib/client/state/threadChanges.ts:44-52` · function · ×1 files · ×1 uses

```ts
export function readOnThreadChanges(read: () => Promise<unknown>, { restMs, isConcerned = () => true }: ThreadReadOptions): PacedRuns
```

Run `read` now, after changes of threads, when some may have gone unheard, and again after a rejection; never twice at a time.

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:350-360` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it once the page reaches the thread's start.

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:83` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:181-183` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:173-175` · function · ×1 files · ×6 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:323-326` · function · ×1 files · ×1 uses

```ts
export async function renameSessionRow(row: SessionRow, title: string): Promise<void>
```

Names the session, also in Pi's terminal.

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:233-236` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every value and read in progress without notifying, so one test's values never reach the next.

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:220-225` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:209-212` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:200-206` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what can change without a change event, for a tab that comes to the front: project lists and architectures
that show files on disk, plugins, and every value whose latest re-read failed.

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:95-106` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`subagentReportResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:91-94` · constant · ×1 files · ×1 uses

```ts
export const subagentReportResource
```

The whole report of a completed subagent, by `<thread id>/<subagent id>`.

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:184-193` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:158` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:296-300` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed, e.g. for a factory agent's session.

**`threadSubagentsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:85-88` · constant · ×1 files · ×1 uses

```ts
export const threadSubagentsResource
```

The subagents each thread started, by its id.

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

**`watchBriefings`** · `src/frontend/lib/client/state/threadChanges.ts:66-76` · function · ×1 files · ×1 uses

```ts
export function watchBriefings(): () => void
```

Read the briefings now and keep them current while anything watches; the watcher subscribes to `briefingsResource`. Returns the stop.

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:268-278` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep the session rows live while anything watches; returns the stop.

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:164-178` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:149` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:152-155` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.
