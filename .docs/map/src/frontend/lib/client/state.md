# `src/frontend/lib/client/state`

Shared client-side resources and live state: thread lists, session rows, live transcripts, files, usage, workspaces.

Framework-free stores the React layers bind to. Thread and session lists are keyed by an optional `{cwd, archived}` filter and re-read whenever the thread socket announces `threads_changed`; a thread's live summary, items and notices come from `liveThread`. Per-thread values that change without a socket event (a thread's factory workspace and its preview) are polled only while a view watches them.

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`fileEvents.ts`](state/fileEvents.ts.md)           | In-page announcements of file moves, changes, removals and closes, merged with the change feed's document events from… |
| [`liveThread.ts`](state/liveThread.ts.md)           | One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection. |
| [`resource.ts`](state/resource.ts.md)               | Shared store for backend values every mounted tab reads, e.g. the model catalog. Consumes one read function per value.… |
| [`resources.ts`](state/resources.ts.md)             | The user-global backend values every tab shows: models, prompts, provider usage, reasoning levels per model, whether… |
| [`sessionRows.ts`](state/sessionRows.ts.md)         | Builds the merged rows (threads plus importable files) of every Pi session list, with read marks and list resources. |
| [`threadLists.ts`](state/threadLists.ts.md)         | Shared resource of the user's thread summaries by filter, plus thread creation and forking that re-read it. |
| [`threadTypes.ts`](state/threadTypes.ts.md)         | The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from… |
| [`threadUsage.ts`](state/threadUsage.ts.md)         | Usage readouts (contract thread-view "Usage") as shared resources: a thread's token sums and every harness's quota… |
| [`threadWorkspace.ts`](state/threadWorkspace.ts.md) | A thread's factory workspace and its preview (contract thread-workspaces) as one shared resource per thread. |
| [`transcript.ts`](state/transcript.ts.md)           | Pure mapping of the engine's transcript items and events onto `ThreadItem`s (contract thread-view, "Mapping engine… |

## Imports from

- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/api/`](api.md)
- [`src/frontend/lib/client/http/`](http.md)
- [`src/frontend/lib/client/streams/`](streams.md)
- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/`](../../../frontend.md)
- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/streams/`](streams.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveThreadState`](state/liveThread.ts.md#interface-LiveThreadState) | interface | ×12 | ×31 |  | `src/frontend/lib/client/state/liveThread.ts:48-59` |
| [`Transcript`](state/threadTypes.ts.md#interface-Transcript) | interface | ×8 | ×16 |  | `src/frontend/lib/client/state/threadTypes.ts:17-24` |
| [`liveThread`](state/liveThread.ts.md#interface-liveThread) | function | ×7 | ×8 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:80-87` |
| [`SessionRow`](state/sessionRows.ts.md#interface-SessionRow) | type | ×6 | ×36 | One row of a session list: a thread, or an interactive session file that opens by importing it. | `src/frontend/lib/client/state/sessionRows.ts:41-43` |
| [`projectDocumentsResource`](state/resources.ts.md#interface-projectDocumentsResource) | constant | ×5 | ×5 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:76-84` |
| [`SessionStatus`](state/sessionRows.ts.md#interface-SessionStatus) | interface | ×4 | ×10 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:51-58` |
| [`threadOfRow`](state/sessionRows.ts.md#interface-threadOfRow) | function | ×4 | ×4 | The thread of `row`: a thread row's own, an importable file imported now (registered to the user). | `src/frontend/lib/client/state/sessionRows.ts:272-277` |
| [`announceFileChange`](state/fileEvents.ts.md#interface-announceFileChange) | function | ×3 | ×4 | Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk,… | `src/frontend/lib/client/state/fileEvents.ts:36-38` |
| [`modelsResource`](state/resources.ts.md#interface-modelsResource) | constant | ×3 | ×4 |  | `src/frontend/lib/client/state/resources.ts:28` |
| [`notesResource`](state/resources.ts.md#interface-notesResource) | constant | ×3 | ×3 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:73` |
| [`onFileMove`](state/fileEvents.ts.md#interface-onFileMove) | function | ×3 | ×3 | Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event).… | `src/frontend/lib/client/state/fileEvents.ts:24-33` |
| [`projectsResource`](state/resources.ts.md#interface-projectsResource) | constant | ×3 | ×4 | The projects, kept current by `watchDocumentLists`. | `src/frontend/lib/client/state/resources.ts:70` |
| [`promptsResource`](state/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:34` |
| [`refresh`](state/resource.ts.md#interface-refresh) | function | ×3 | ×3 | `invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value. | `src/frontend/lib/client/state/resource.ts:202-206` |
| [`threadWorkspaceResource`](state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/threadWorkspace.ts:15-17` |
| [`watchDocumentLists`](state/resources.ts.md#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe. | `src/frontend/lib/client/state/resources.ts:174-234` |
| [`Resource`](state/resource.ts.md#interface-Resource) | interface | ×2 | ×3 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:7-20` |
| [`announceFileRemoval`](state/fileEvents.ts.md#interface-announceFileRemoval) | function | ×2 | ×2 | Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). Its own change events never… | `src/frontend/lib/client/state/fileEvents.ts:57-59` |
| [`architectureResource`](state/resources.ts.md#interface-architectureResource) | constant | ×2 | ×6 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:99` |
| [`deleteSessionRow`](state/sessionRows.ts.md#interface-deleteSessionRow) | function | ×2 | ×2 | Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk. | `src/frontend/lib/client/state/sessionRows.ts:312-317` |
| [`fileRootsEnabledResource`](state/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:40` |
| [`markThreadRead`](state/sessionRows.ts.md#interface-markThreadRead) | function | ×2 | ×2 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:171-176` |
| [`refreshProjectDocuments`](state/resources.ts.md#interface-refreshProjectDocuments) | function | ×2 | ×11 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:108-110` |
| [`refreshRootTree`](state/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:127-129` |
| [`rootTreeResource`](state/resources.ts.md#interface-rootTreeResource) | constant | ×2 | ×2 | The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines. | `src/frontend/lib/client/state/resources.ts:90` |
| [`Dialog`](state/threadTypes.ts.md#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: a secret request or an extension dialog (select, confirm, input). | `src/frontend/lib/client/state/threadTypes.ts:15` |
| [`FileMove`](state/fileEvents.ts.md#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/client/state/fileEvents.ts:6-9` |
| [`IDLE_SESSION_STATUS`](state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:60` |
| [`LiveNotice`](state/liveThread.ts.md#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:41-46` |
| [`LiveThread`](state/liveThread.ts.md#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:61-67` |
| [`ResourceFamily`](state/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×2 | One resource per key, created on first use, and the members created so far. | `src/frontend/lib/client/state/resource.ts:181-185` |
| [`SessionNode`](state/sessionRows.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:45-48` |
| [`allDocumentsResource`](state/resources.ts.md#interface-allDocumentsResource) | constant | ×1 | ×1 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:87` |
| [`announceFileClosed`](state/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:74-76` |
| [`announceFileMove`](state/fileEvents.ts.md#interface-announceFileMove) | function | ×1 | ×1 | Tell every `onFileMove` listener that this device renamed a file, before any tab follows the new path. | `src/frontend/lib/client/state/fileEvents.ts:19-21` |
| [`archiveSessionRow`](state/sessionRows.ts.md#interface-archiveSessionRow) | function | ×1 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:304-309` |
| [`backendConfigResource`](state/resources.ts.md#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background. | `src/frontend/lib/client/state/resources.ts:26` |
| [`cacheHitRateOf`](state/threadUsage.ts.md#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:17-20` |
| [`createResource`](state/resource.ts.md#interface-createResource) | function | ×1 | ×1 | Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies… | `src/frontend/lib/client/state/resource.ts:50-178` |
| [`createThread`](state/threadLists.ts.md#interface-createThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:38-43` |
| [`currentReadMarks`](state/sessionRows.ts.md#interface-currentReadMarks) | function | ×1 | ×2 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:148-151` |
| [`forgetProjectDocuments`](state/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:121-124` |
| [`forkListedThread`](state/threadLists.ts.md#interface-forkListedThread) | function | ×1 | ×1 | A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:46-51` |
| [`harnessUsageResource`](state/threadUsage.ts.md#interface-harnessUsageResource) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:10` |
| [`harnessesResource`](state/threadLists.ts.md#interface-harnessesResource) | constant | ×1 | ×2 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:17` |
| [`historiesResource`](state/resources.ts.md#interface-historiesResource) | constant | ×1 | ×3 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:102-105` |
| [`loadThreadState`](state/transcript.ts.md#interface-loadThreadState) | function | ×1 | ×1 | The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's… | `src/frontend/lib/client/state/transcript.ts:58-67` |
| [`observeSessionThreads`](state/sessionRows.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:254-267` |
| [`onFileChange`](state/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another… | `src/frontend/lib/client/state/fileEvents.ts:41-54` |
| [`onFileClosed`](state/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened… | `src/frontend/lib/client/state/fileEvents.ts:79-82` |
| [`onFileRemoval`](state/fileEvents.ts.md#interface-onFileRemoval) | function | ×1 | ×1 | Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by… | `src/frontend/lib/client/state/fileEvents.ts:62-71` |
| [`piCatalogResource`](state/resources.ts.md#interface-piCatalogResource) | constant | ×1 | ×1 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:31` |
| [`pinSessionRow`](state/sessionRows.ts.md#interface-pinSessionRow) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:298-302` |
| [`providerUsageResource`](state/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:57` |
| [`readSessionTranscript`](state/sessionRows.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only. | `src/frontend/lib/client/state/sessionRows.ts:320-331` |
| [`reasoningLevelsResource`](state/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:37` |
| [`refreshDocumentLists`](state/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:116-118` |
| [`refreshProviderUsage`](state/resources.ts.md#interface-refreshProviderUsage) | function | ×1 | ×1 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:60-62` |
| [`resetResources`](state/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every resource's value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:222-225` |
| [`retryWhenStale`](state/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:214-219` |
| [`revalidateMounts`](state/resources.ts.md#interface-revalidateMounts) | function | ×1 | ×1 | Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event. | `src/frontend/lib/client/state/resources.ts:144-146` |
| [`revalidateOnActivation`](state/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one… | `src/frontend/lib/client/state/resources.ts:137-141` |
| [`searchSessionThreads`](state/sessionRows.ts.md#interface-searchSessionThreads) | function | ×1 | ×1 | Threads whose transcripts match `query`, none for a blank query. | `src/frontend/lib/client/state/sessionRows.ts:334-337` |
| [`sessionForest`](state/sessionRows.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:94-105` |
| [`sessionRowList`](state/sessionRows.ts.md#interface-sessionRowList) | function | ×1 | ×1 | The merged rows of `filter`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:215-223` |
| [`sessionStatus`](state/sessionRows.ts.md#interface-sessionStatus) | function | ×1 | ×2 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:114-126` |
| [`subscribeReadMarks`](state/sessionRows.ts.md#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:186-195` |
| [`templateSetsResource`](state/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:96` |
| [`threadListResource`](state/threadLists.ts.md#interface-threadListResource) | function | ×1 | ×1 | The user's threads matching `filter`. | `src/frontend/lib/client/state/threadLists.ts:24-26` |
| [`threadOfSession`](state/sessionRows.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive… | `src/frontend/lib/client/state/sessionRows.ts:283-296` |
| [`threadUsageResource`](state/threadUsage.ts.md#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:12-14` |
| [`watchSessionRows`](state/sessionRows.ts.md#interface-watchSessionRows) | function | ×1 | ×1 | Keep every session row list live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:242-251` |
| [`watchThreadLists`](state/threadLists.ts.md#interface-watchThreadLists) | function | ×1 | ×1 | Keep every thread list live; returns the stop. | `src/frontend/lib/client/state/threadLists.ts:33-35` |
| [`watchThreadWorkspace`](state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | function | ×1 | ×1 | Poll the thread's workspace while at least one caller watches it; the returned function ends this caller's watch. | `src/frontend/lib/client/state/threadWorkspace.ts:48-61` |
| [`worktreesResource`](state/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by mount path. | `src/frontend/lib/client/state/resources.ts:93` |

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:48-59` · interface · ×12 files · ×31 uses

```ts
export interface LiveThreadState
```

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:17-24` · interface · ×8 files · ×16 uses

```ts
export interface Transcript
```

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:80-87` · function · ×7 files · ×8 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:41-43` · type · ×6 files · ×36 uses

```ts
export type SessionRow
```

One row of a session list: a thread, or an interactive session file that opens by importing it.

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:76-84` · constant · ×5 files · ×5 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:51-58` · interface · ×4 files · ×10 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`threadOfRow`** · `src/frontend/lib/client/state/sessionRows.ts:272-277` · function · ×4 files · ×4 uses

```ts
export async function threadOfRow(row: SessionRow): Promise<ThreadSummary>
```

The thread of `row`: a thread row's own, an importable file imported now (registered to the user).

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:36-38` · function · ×3 files · ×4 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk, and this device announces its own changes through the backend (their change events never come back).

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:28` · constant · ×3 files · ×4 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:73` · constant · ×3 files · ×3 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:24-33` · function · ×3 files · ×3 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event). Returns the unsubscribe.

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:70` · constant · ×3 files · ×4 uses

```ts
export const projectsResource
```

The projects, kept current by `watchDocumentLists`.

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:34` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`refresh`** · `src/frontend/lib/client/state/resource.ts:202-206` · function · ×3 files · ×3 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

`invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value.

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function threadWorkspaceResource(threadId: string): Resource<ThreadWorkspaceState>
```

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:174-234` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe.

- A mount added or removed, on any device or by listing Pi sessions (which mounts their repositories), reads the mounts again
- A change to the project catalog, on any device, reads the projects again
- A change to a project's file list, on any device, reads that project's documents and all documents again
- A deleted project lists nothing, all documents read again
- A note created or moved on any device reads the notes again
- An architecture source created or moved on any device reads its project's list again, a deleted one leaves it
- A change to a project's architecture on another device reads its workspace again (this device's writes set their answer), or forgets it while no window shows it
- A file deleted here or elsewhere leaves every list at once, a list reads again when the file lay in one of its folder entries
- A file created inside a folder entry or a mount, or a mounted file renamed, reads the lists that show it again
- New chat histories read the projects again, whose entries show the chats' labels; not the first histories read, which the projects' own startup read already reflects

**`Resource`** · `src/frontend/lib/client/state/resource.ts:7-20` · interface · ×2 files · ×3 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`announceFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:57-59` · function · ×2 files · ×2 uses

```ts
export function announceFileRemoval(path: string): void
```

Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). Its own change events never come back.

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:99` · constant · ×2 files · ×6 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:312-317` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk.

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:40` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:171-176` · function · ×2 files · ×2 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:108-110` · function · ×2 files · ×11 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:127-129` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:90` · constant · ×2 files · ×2 uses

```ts
export const rootTreeResource
```

The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines.

**`Dialog`** · `src/frontend/lib/client/state/threadTypes.ts:15` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: a secret request or an extension dialog (select, confirm, input).

**`FileMove`** · `src/frontend/lib/client/state/fileEvents.ts:6-9` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:60` · constant · ×1 files · ×1 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:41-46` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:61-67` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:181-185` · interface · ×1 files · ×2 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use, and the members created so far.

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:45-48` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:87` · constant · ×1 files · ×1 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`announceFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function announceFileMove(move: FileMove): void
```

Tell every `onFileMove` listener that this device renamed a file, before any tab follows the new path.

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:304-309` · function · ×1 files · ×2 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:26` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background.

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:17-20` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

**`createResource`** · `src/frontend/lib/client/state/resource.ts:50-178` · function · ×1 files · ×1 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: { same?: (current: T, next: T) => boolean },
): Resource<T>
```

Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies nobody.

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:38-43` · function · ×1 files · ×1 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:148-151` · function · ×1 files · ×2 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:121-124` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`forkListedThread`** · `src/frontend/lib/client/state/threadLists.ts:46-51` · function · ×1 files · ×1 uses

```ts
export async function forkListedThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user.

**`harnessUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:10` · constant · ×1 files · ×1 uses

```ts
export const harnessUsageResource
```

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:17` · constant · ×1 files · ×2 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:102-105` · constant · ×1 files · ×3 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`loadThreadState`** · `src/frontend/lib/client/state/transcript.ts:58-67` · function · ×1 files · ×1 uses

```ts
export function loadThreadState(
  threadId: string, items: TranscriptItem[], status: ThreadStatus, checkpoints: Checkpoint[] = [], history: ThreadItem[] = [],
): ThreadState
```

The state of a transcript read whole (`GET /items`, `GET /checkpoints`), before any event, behind an imported thread's `history`.

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:254-267` · function · ×1 files · ×1 uses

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

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:62-71` · function · ×1 files · ×1 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by another one (a `delete` change event). Returns the unsubscribe.

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:31` · constant · ×1 files · ×1 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:298-302` · function · ×1 files · ×1 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:57` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:320-331` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow): Promise<Transcript>
```

The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only.

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:37` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:116-118` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:222-225` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every resource's value and read in progress without notifying, so one test's values never reach the next.

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:214-219` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:144-146` · function · ×1 files · ×1 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event.

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:137-141` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one request per value.

- Every project list holding a folder entry, whose disk tree it embeds, or architecture sources, which a file mount keeps on disk
- Every value whose latest re-read failed

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:334-337` · function · ×1 files · ×1 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a blank query.

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:94-105` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`sessionRowList`** · `src/frontend/lib/client/state/sessionRows.ts:215-223` · function · ×1 files · ×1 uses

```ts
export function sessionRowList(filter: ThreadListFilter = {}): Resource<SessionRow[]>
```

The merged rows of `filter`, newest first.

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:114-126` · function · ×1 files · ×2 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:186-195` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:96` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`threadListResource`** · `src/frontend/lib/client/state/threadLists.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function threadListResource(filter: ThreadListFilter = {}): Resource<ThreadSummary[]>
```

The user's threads matching `filter`.

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:283-296` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive file
imported now. Null when no interactive file has the id (a factory agent's session, contract legacy-session-transcript).

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:242-251` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep every session row list live while anything watches; returns the stop.

**`watchThreadLists`** · `src/frontend/lib/client/state/threadLists.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function watchThreadLists(): () => void
```

Keep every thread list live; returns the stop.

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:48-61` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Poll the thread's workspace while at least one caller watches it; the returned function ends this caller's watch.

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:93` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by mount path.
