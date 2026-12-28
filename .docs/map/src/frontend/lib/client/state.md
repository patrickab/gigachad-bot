# `src/frontend/lib/client/state`

Shared in-browser copies of backend data, such as projects, documents and agent threads, kept current for all views.

Many views show the same values at once: the sidebar, pickers, tabs and open threads. They share one copy and one request here, so a change made in one place shows in all of them. An agent thread is one conversation with a coding agent; its transcript is translated here from the agent engine's format into the shapes the views render, so most changes of that format stop here; dialog requests and the data of items only one agent program has are passed on as they came.

A view subscribes to a value, which is read over HTTP and cached in module memory by `resource.ts`. Signals from the live streams, or announcements that a file changed, mark a value as outdated; it is read again if someone still watches it, and a failed re-read keeps the old value. Deleting, renaming and moving a document go through `documentChanges.ts`, which sends the request, announces the affected files and reads the affected lists again. The lists of the agent factory, which runs coding agents in the background, cost the host a process per read: `factoryViews.ts` declares what each view reads of them, how long that read rests and which change notices outdate it, and after such a notice `factoryReads.ts` reads a list again only while a view of it is visible. An open thread works differently: once the first view has opened it and the backend says its subscription stands, `liveThread.ts` reads the transcript, then applies the socket's events to it through `transcript.ts`, holds back events that arrive during a reload, and once the last view has closed keeps the state current for a while, for a few threads at most, before it drops it. A thread's code workspace has no change event, so it is polled while a view watches it.

## Boundaries

- Views show the transcript shapes offered here, not the agent engine's own items or events; the queue of held follow-up messages still searches the engine's items itself, and views also import other thread types from `src/frontend/lib/domain/threads.ts`
- A file change, move or deletion made on this device must be announced here, by the code that made it or by the disk file watcher, because the change feed's file events leave out this device's own writes
- Coding threads are created and forked at a checkpoint through here, not by a bare backend call, or the new thread's first view lacks its model until its first read; side questions and workbench chats start through other routes
- Views that keep showing a factory list read it through the hook `useFactoryRead`, which tells this directory whether they are visible; the factory's agent window reads the wave list once, without the hook

## Where to change

- Share a new backend value between views, or change when a list is read again: `src/frontend/lib/client/state/resources.ts`
- Change what follows deleting, renaming or moving a document: `src/frontend/lib/client/state/documentChanges.ts`
- Change what a view reads of the agent factory, or how its reads are paced: `src/frontend/lib/client/state/factoryReads.ts`, `src/frontend/lib/client/state/factoryViews.ts`
- Show a new kind of agent output or event in the transcript: `src/frontend/lib/client/state/threadTypes.ts`, `src/frontend/lib/client/state/transcript.ts`
- Fix missing, doubled or late updates in an open thread: `src/frontend/lib/client/state/liveThread.ts`
- Change the lists of agent sessions, their unread marks or status dots: `src/frontend/lib/client/state/sessionRows.ts`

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
| [`threadLists.ts`](state/threadLists.ts.md)           | Shares the catalogue of agent engines and their models with all views, and starts or forks agent threads. |
| [`threadTypes.ts`](state/threadTypes.ts.md)           | Defines the thread and transcript shapes every agent view renders, whichever engine runs the thread. |
| [`threadUsage.ts`](state/threadUsage.ts.md)           | Shares an agent thread's token and cost sums between views and adds each ended turn to them. |
| [`threadWorkspace.ts`](state/threadWorkspace.ts.md)   | Shares and polls the state of an agent thread's code workspace and preview while a view watches it. |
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
| [`LiveThreadState`](state/liveThread.ts.md#interface-LiveThreadState) | interface | ×19 | ×63 |  | `src/frontend/lib/client/state/liveThread.ts:65-76` |
| [`liveThread`](state/liveThread.ts.md#interface-liveThread) | function | ×16 | ×20 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:125-132` |
| [`SessionRow`](state/sessionRows.ts.md#interface-SessionRow) | interface | ×9 | ×49 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:32-40` |
| [`FACTORY_VIEWS`](state/factoryViews.ts.md#interface-FACTORY_VIEWS) | constant | ×7 | ×13 |  | `src/frontend/lib/client/state/factoryViews.ts:43-75` |
| [`Transcript`](state/threadTypes.ts.md#interface-Transcript) | interface | ×7 | ×12 |  | `src/frontend/lib/client/state/threadTypes.ts:17-24` |
| [`projectDocumentsResource`](state/resources.ts.md#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:134-142` |
| [`refresh`](state/resource.ts.md#interface-refresh) | function | ×7 | ×7 | `invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value. | `src/frontend/lib/client/state/resource.ts:210-214` |
| [`factoryRead`](state/factoryReads.ts.md#interface-factoryRead) | function | ×6 | ×6 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:206-213` |
| [`SessionStatus`](state/sessionRows.ts.md#interface-SessionStatus) | interface | ×5 | ×17 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:57-72` |
| [`onFileMove`](state/fileEvents.ts.md#interface-onFileMove) | function | ×5 | ×6 | Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event).… | `src/frontend/lib/client/state/fileEvents.ts:24-33` |
| [`projectsResource`](state/resources.ts.md#interface-projectsResource) | constant | ×5 | ×8 | The projects, kept current by `watchDocumentLists`. | `src/frontend/lib/client/state/resources.ts:128` |
| [`threadWorkspaceResource`](state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | constant | ×5 | ×10 | The workspace and preview of each thread, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:18-21` |
| [`announceFileChange`](state/fileEvents.ts.md#interface-announceFileChange) | function | ×4 | ×5 | Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk,… | `src/frontend/lib/client/state/fileEvents.ts:36-38` |
| [`modelsResource`](state/resources.ts.md#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:76` |
| [`notesResource`](state/resources.ts.md#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:131` |
| [`rootTreeKey`](state/resources.ts.md#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:148-149` |
| [`rootTreeResource`](state/resources.ts.md#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:152` |
| [`agentsResource`](state/resources.ts.md#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with; a picker reads it on every mount, as the owner's files are edited outside the… | `src/frontend/lib/client/state/resources.ts:82` |
| [`architectureResource`](state/resources.ts.md#interface-architectureResource) | constant | ×3 | ×8 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:167-170` |
| [`archiveSessionRow`](state/sessionRows.ts.md#interface-archiveSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:405-411` |
| [`claudeApiKeysResource`](state/resources.ts.md#interface-claudeApiKeysResource) | constant | ×3 | ×4 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:117` |
| [`deleteSessionRow`](state/sessionRows.ts.md#interface-deleteSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:413-417` |
| [`markThreadRead`](state/sessionRows.ts.md#interface-markThreadRead) | function | ×3 | ×3 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:177-182` |
| [`onFileRemoval`](state/fileEvents.ts.md#interface-onFileRemoval) | function | ×3 | ×3 | Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by… | `src/frontend/lib/client/state/fileEvents.ts:62-71` |
| [`onResourcesReset`](state/resource.ts.md#interface-onResourcesReset) | function | ×3 | ×3 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:230-232` |
| [`pinSessionRow`](state/sessionRows.ts.md#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:373-389` |
| [`promptsResource`](state/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:85` |
| [`renameDocument`](state/documentChanges.ts.md#interface-renameDocument) | function | ×3 | ×3 | Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. | `src/frontend/lib/client/state/documentChanges.ts:18-27` |
| [`watchDocumentLists`](state/resources.ts.md#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe. | `src/frontend/lib/client/state/resources.ts:267-331` |
| [`IDLE_SESSION_STATUS`](state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | constant | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:74` |
| [`allDocumentsResource`](state/resources.ts.md#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:145` |
| [`createResource`](state/resource.ts.md#interface-createResource) | function | ×2 | ×2 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:55-183` |
| [`createThread`](state/threadLists.ts.md#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:14-18` |
| [`currentReadMarks`](state/sessionRows.ts.md#interface-currentReadMarks) | function | ×2 | ×3 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:154-157` |
| [`deleteDocument`](state/documentChanges.ts.md#interface-deleteDocument) | function | ×2 | ×2 | Delete `path` from project `scope` (the loose notes for ""). | `src/frontend/lib/client/state/documentChanges.ts:12-15` |
| [`fileRootsEnabledResource`](state/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:94` |
| [`harnessesResource`](state/threadLists.ts.md#interface-harnessesResource) | constant | ×2 | ×3 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:11` |
| [`hostsResource`](state/resources.ts.md#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:125` |
| [`piCatalogResource`](state/resources.ts.md#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:79` |
| [`refreshProviderUsage`](state/resources.ts.md#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:120-122` |
| [`refreshRootTree`](state/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:198-200` |
| [`resourceFamily`](state/resource.ts.md#interface-resourceFamily) | function | ×2 | ×2 | One resource per key, created on first use with `options`, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:193-207` |
| [`revalidateMounts`](state/resources.ts.md#interface-revalidateMounts) | function | ×2 | ×2 | Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event. | `src/frontend/lib/client/state/resources.ts:224-226` |
| [`searchSessionThreads`](state/sessionRows.ts.md#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:437-440` |
| [`sessionRowList`](state/sessionRows.ts.md#interface-sessionRowList) | function | ×2 | ×2 | The rows of `filter`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:256-270` |
| [`sessionStatus`](state/sessionRows.ts.md#interface-sessionStatus) | function | ×2 | ×3 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:121-132` |
| [`subagentThreadsResource`](state/threadWorkspace.ts.md#interface-subagentThreadsResource) | constant | ×2 | ×3 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:30-33` |
| [`subscribeFactoryReads`](state/factoryReads.ts.md#interface-subscribeFactoryReads) | function | ×2 | ×3 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:227-230` |
| [`unmergedThreadsResource`](state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:24-27` |
| [`Dialog`](state/threadTypes.ts.md#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: an extension dialog (select, confirm, input). | `src/frontend/lib/client/state/threadTypes.ts:15` |
| [`FactoryReadAction`](state/factoryReads.ts.md#interface-FactoryReadAction) | type | ×1 | ×1 |  | `src/frontend/lib/client/state/factoryReads.ts:26` |
| [`FactoryReadAnswers`](state/factoryReads.ts.md#interface-FactoryReadAnswers) | type | ×1 | ×1 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:24` |
| [`FactoryViewRead`](state/factoryViews.ts.md#interface-FactoryViewRead) | interface | ×1 | ×1 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:25-32` |
| [`FactoryWork`](state/sessionRows.ts.md#interface-FactoryWork) | interface | ×1 | ×7 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:51-54` |
| [`FileMove`](state/fileEvents.ts.md#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/client/state/fileEvents.ts:6-9` |
| [`KEEP_EQUAL`](state/resources.ts.md#interface-KEEP_EQUAL) | constant | ×1 | ×1 | For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders. | `src/frontend/lib/client/state/resources.ts:28` |
| [`LiveNotice`](state/liveThread.ts.md#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:58-63` |
| [`LiveThread`](state/liveThread.ts.md#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:78-88` |
| [`Resource`](state/resource.ts.md#interface-Resource) | interface | ×1 | ×3 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:7-20` |
| [`ResourceFamily`](state/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×2 | One resource per key, created on first use, and the members created so far. | `src/frontend/lib/client/state/resource.ts:186-190` |
| [`SESSION_WAVE_PARTS`](state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:20` |
| [`SessionNode`](state/sessionRows.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:42-45` |
| [`WorkspaceJob`](state/sessionRows.ts.md#interface-WorkspaceJob) | type | ×1 | ×1 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:48` |
| [`announceFileClosed`](state/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:74-76` |
| [`backendConfigResource`](state/resources.ts.md#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:31` |
| [`cacheHitRateOf`](state/threadUsage.ts.md#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:57-60` |
| [`chatToolsResource`](state/resources.ts.md#interface-chatToolsResource) | constant | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:74` |
| [`claudeAccountsResource`](state/resources.ts.md#interface-claudeAccountsResource) | constant | ×1 | ×3 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:114` |
| [`forgetProjectDocuments`](state/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:192-195` |
| [`forkListedThread`](state/threadLists.ts.md#interface-forkListedThread) | function | ×1 | ×1 | A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:21-25` |
| [`heldFactoryAnswers`](state/factoryReads.ts.md#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:221-224` |
| [`historiesResource`](state/resources.ts.md#interface-historiesResource) | constant | ×1 | ×3 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:173-176` |
| [`holdsUnmergedWork`](state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew; a failed or slow read answers from the last one,… | `src/frontend/lib/client/state/threadWorkspace.ts:39-42` |
| [`loadBackendConfigAtStart`](state/resources.ts.md#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider` (the phone's), again until it is read. Each attempt is bounded:… | `src/frontend/lib/client/state/resources.ts:43-71` |
| [`moveDocument`](state/documentChanges.ts.md#interface-moveDocument) | function | ×1 | ×1 | Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. | `src/frontend/lib/client/state/documentChanges.ts:30-34` |
| [`moveDocumentToFolder`](state/documentChanges.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. | `src/frontend/lib/client/state/documentChanges.ts:37-42` |
| [`observeSessionThreads`](state/sessionRows.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:343-356` |
| [`onFileChange`](state/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another… | `src/frontend/lib/client/state/fileEvents.ts:41-54` |
| [`onFileClosed`](state/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened… | `src/frontend/lib/client/state/fileEvents.ts:79-82` |
| [`pluginsResource`](state/resources.ts.md#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:91` |
| [`previewModelsResource`](state/resources.ts.md#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:34` |
| [`providerUsageResource`](state/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:111` |
| [`readSessionTranscript`](state/sessionRows.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, an imported one's history before it when the page reaches the thread's start. | `src/frontend/lib/client/state/sessionRows.ts:424-434` |
| [`reasoningLevelsResource`](state/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:88` |
| [`refreshDocumentLists`](state/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:187-189` |
| [`refreshProjectDocuments`](state/resources.ts.md#interface-refreshProjectDocuments) | function | ×1 | ×6 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:179-181` |
| [`refreshShownFactoryReads`](state/factoryReads.ts.md#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:216-218` |
| [`renameSessionRow`](state/sessionRows.ts.md#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:392-395` |
| [`resetResources`](state/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every resource's value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:235-238` |
| [`retryWhenStale`](state/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:222-227` |
| [`revalidateCheckout`](state/resources.ts.md#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:218-221` |
| [`revalidateOnActivation`](state/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one… | `src/frontend/lib/client/state/resources.ts:210-215` |
| [`sessionForest`](state/sessionRows.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:101-112` |
| [`subscribeReadMarks`](state/sessionRows.ts.md#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:192-201` |
| [`templateSetsResource`](state/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:164` |
| [`threadOfSession`](state/sessionRows.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:364-368` |
| [`threadUsageResource`](state/threadUsage.ts.md#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:25-27` |
| [`watchSessionRows`](state/sessionRows.ts.md#interface-watchSessionRows) | function | ×1 | ×1 | Keep every session row list live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:330-340` |
| [`watchThreadWorkspace`](state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:97-111` |
| [`worktreesKey`](state/resources.ts.md#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:155` |
| [`worktreesResource`](state/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:158-161` |

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:65-76` · interface · ×19 files · ×63 uses

```ts
export interface LiveThreadState
```

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:125-132` · function · ×16 files · ×20 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:32-40` · interface · ×9 files · ×49 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:43-75` · constant · ×7 files · ×13 uses

```ts
export const FACTORY_VIEWS
```

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:17-24` · interface · ×7 files · ×12 uses

```ts
export interface Transcript
```

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:134-142` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`refresh`** · `src/frontend/lib/client/state/resource.ts:210-214` · function · ×7 files · ×7 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

`invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value.

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:206-213` · function · ×6 files · ×6 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:57-72` · interface · ×5 files · ×17 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:24-33` · function · ×5 files · ×6 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event). Returns the unsubscribe.

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:128` · constant · ×5 files · ×8 uses

```ts
export const projectsResource
```

The projects, kept current by `watchDocumentLists`.

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:18-21` · constant · ×5 files · ×10 uses

```ts
export const threadWorkspaceResource
```

The workspace and preview of each thread, by its id.

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:36-38` · function · ×4 files · ×5 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk, and this device announces its own changes through the backend (their change events never come back).

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:76` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:131` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:148-149` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:152` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:82` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with; a picker reads it on every mount, as the owner's files are edited outside the app.

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:167-170` · constant · ×3 files · ×8 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:405-411` · function · ×3 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:117` · constant · ×3 files · ×4 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:413-417` · function · ×3 files · ×3 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:177-182` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:62-71` · function · ×3 files · ×3 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by another one (a `delete` change event). Returns the unsubscribe.

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:230-232` · function · ×3 files · ×3 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:373-389` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:85` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`renameDocument`** · `src/frontend/lib/client/state/documentChanges.ts:18-27` · function · ×3 files · ×3 uses

```ts
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument>
```

Rename `path` of project `scope` (a note when empty) and resolve with the renamed document.

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:267-331` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe.

- A chat created, moved or deleted on any device reads the chat histories again, not the save of a listed one
- A mount added or removed, on any device or by listing Pi sessions (which mounts their repositories), reads the mounts again, and the projects, whose folder can be a mount
- A change to the project catalog, on any device, reads the projects again
- A change to a project's file list, on any device, reads that project's documents and all documents again
- A deleted project lists nothing, all documents read again
- A note created or moved on any device reads the notes again
- An architecture source created or moved on any device reads its project's list again, a deleted one leaves it
- A change to a project's architecture on another device reads its workspace again (this device's writes set their answer), or forgets it while no window shows it
- A file deleted here or elsewhere leaves every list at once, a list reads again when the file lay in one of its folder entries
- A file created inside a folder entry or a mount, or a mounted file renamed, reads the lists that show it again
- New chat histories read the projects again, whose entries show the chats' labels; not the first histories read, which the projects' own startup read already reflects

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:74` · constant · ×2 files · ×2 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:145` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`createResource`** · `src/frontend/lib/client/state/resource.ts:55-183` · function · ×2 files · ×2 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:14-18` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:154-157` · function · ×2 files · ×3 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

**`deleteDocument`** · `src/frontend/lib/client/state/documentChanges.ts:12-15` · function · ×2 files · ×2 uses

```ts
export async function deleteDocument(scope: string, path: string): Promise<void>
```

Delete `path` from project `scope` (the loose notes for "").

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:94` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:11` · constant · ×2 files · ×3 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:125` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:79` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:120-122` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:198-200` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:193-207` · function · ×2 files · ×2 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

One resource per key, created on first use with `options`, e.g. the reasoning levels of each model.

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:224-226` · function · ×2 files · ×2 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event.

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:437-440` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

**`sessionRowList`** · `src/frontend/lib/client/state/sessionRows.ts:256-270` · function · ×2 files · ×2 uses

```ts
export function sessionRowList(filter: ThreadListFilter = {}): Resource<SessionRow[]>
```

The rows of `filter`, newest first.

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:121-132` · function · ×2 files · ×3 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:30-33` · constant · ×2 files · ×3 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:227-230` · function · ×2 files · ×3 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

**`unmergedThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:24-27` · constant · ×2 files · ×4 uses

```ts
export const unmergedThreadsResource
```

The ids of the threads whose workspace holds work not merged yet, also once its worktree was released.

**`Dialog`** · `src/frontend/lib/client/state/threadTypes.ts:15` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: an extension dialog (select, confirm, input).

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:26` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAction
```

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:24` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:25-32` · interface · ×1 files · ×1 uses

```ts
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction>
```

One read a view declares in `FACTORY_VIEWS`.

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:51-54` · interface · ×1 files · ×7 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

**`FileMove`** · `src/frontend/lib/client/state/fileEvents.ts:6-9` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

**`KEEP_EQUAL`** · `src/frontend/lib/client/state/resources.ts:28` · constant · ×1 files · ×1 uses

```ts
export const KEEP_EQUAL
```

For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders.

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:58-63` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:78-88` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

**`Resource`** · `src/frontend/lib/client/state/resource.ts:7-20` · interface · ×1 files · ×3 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:186-190` · interface · ×1 files · ×2 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use, and the members created so far.

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/state/factoryViews.ts:20` · constant · ×1 files · ×1 uses

```ts
export const SESSION_WAVE_PARTS
```

The parts of `waves.list` a session's readers show.

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:42-45` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:48` · type · ×1 files · ×1 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:31` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:74` · constant · ×1 files · ×1 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:114` · constant · ×1 files · ×3 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:192-195` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`forkListedThread`** · `src/frontend/lib/client/state/threadLists.ts:21-25` · function · ×1 files · ×1 uses

```ts
export async function forkListedThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user.

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:221-224` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:173-176` · constant · ×1 files · ×3 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew; a failed or slow read answers from the last one, false without one.

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:43-71` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider` (the phone's), again until it is read. Each attempt is bounded:
one that hangs on a dead connection is aborted and the next takes a fresh one. A refused login
(401, 403) is not repeated. Returns the stop.

**`moveDocument`** · `src/frontend/lib/client/state/documentChanges.ts:30-34` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromScope: string, toScope: string): Promise<void>
```

Move `path` from project `fromScope` into project `toScope`, "" being the loose notes.

**`moveDocumentToFolder`** · `src/frontend/lib/client/state/documentChanges.ts:37-42` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<void>
```

Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file.

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:343-356` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

**`onFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:41-54` · function · ×1 files · ×1 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another device, through the backend, on disk (file watcher), or announced by this device. Returns the unsubscribe.

**`onFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened another file. A file only hidden (its editor closed in a tab that still holds it) is not closed. Returns the unsubscribe.

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:91` · constant · ×1 files · ×2 uses

```ts
export const pluginsResource
```

The plugins of every project that has one, by project slug; their folders change without an event.

**`previewModelsResource`** · `src/frontend/lib/client/state/resources.ts:34` · constant · ×1 files · ×2 uses

```ts
export const previewModelsResource
```

What a preview's model calls run on, null outside a preview.

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:111` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:424-434` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, an imported one's history before it when the page reaches the thread's start.

A thread held live and loaded (open in a tab) answers from its live state, without a request.

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:88` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:187-189` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:179-181` · function · ×1 files · ×6 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:216-218` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:392-395` · function · ×1 files · ×1 uses

```ts
export async function renameSessionRow(row: SessionRow, title: string): Promise<void>
```

Names the session, also in Pi's terminal.

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:235-238` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every resource's value and read in progress without notifying, so one test's values never reach the next.

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:222-227` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:218-221` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:210-215` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one request per value.

- Every project list holding a folder entry, whose disk tree it embeds, or architecture sources, which a file mount keeps on disk
- Every project's architecture, whose `.c4` files an agent or a git checkout can change on disk; one no longer shown is forgotten
- The plugins of every project
- Every value whose latest re-read failed

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:101-112` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:192-201` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:164` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:364-368` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed
(a factory agent's session, contract legacy-session-transcript).

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:330-340` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep every session row list live while anything watches; returns the stop.

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:97-111` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:155` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:158-161` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.
