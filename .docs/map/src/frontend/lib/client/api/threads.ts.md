# `src/frontend/lib/client/api/threads.ts`

Agent-thread routes (`backend/routes/threads.py`, contract threads-http-api): the only browser code that knows their…

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../generated/openapi.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](workbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadListFilter`](#interface-ThreadListFilter) | interface | ×4 | ×9 |  | `src/frontend/lib/client/api/threads.ts:16-19` |
| [`fetchThreadItems`](#interface-fetchThreadItems) | function | ×4 | ×4 | The whole persisted transcript, oldest first. | `src/frontend/lib/client/api/threads.ts:69-73` |
| [`sendToThread`](#interface-sendToThread) | function | ×4 | ×4 |  | `src/frontend/lib/client/api/threads.ts:122-124` |
| [`archiveThread`](#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:147-149` |
| [`fetchLegacySessionItems`](#interface-fetchLegacySessionItems) | function | ×3 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/client/api/threads.ts:99-103` |
| [`fetchThreadHistory`](#interface-fetchThreadHistory) | function | ×3 | ×3 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/client/api/threads.ts:106-110` |
| [`deleteThread`](#interface-deleteThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:151-153` |
| [`fetchThreads`](#interface-fetchThreads) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:51-53` |
| [`interruptThread`](#interface-interruptThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:135-137` |
| [`pinThread`](#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:143-145` |
| [`searchThreads`](#interface-searchThreads) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:60-62` |
| [`LegacySessionItems`](#interface-LegacySessionItems) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:75-79` |
| [`NewThread`](#interface-NewThread) | type | ×1 | ×1 | A new thread; `role` names a role file, absent for a plain coding thread. | `src/frontend/lib/client/api/threads.ts:22` |
| [`RemoveTurnOptions`](#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:187-192` |
| [`answerThreadDialog`](#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:165-167` |
| [`answerThreadSecret`](#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/client/api/threads.ts:256-260` |
| [`declineThreadSecret`](#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:262-264` |
| [`fetchHarnessUsage`](#interface-fetchHarnessUsage) | function | ×1 | ×1 | Quota meters per harness that reports them. | `src/frontend/lib/client/api/threads.ts:280-282` |
| [`fetchHarnesses`](#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:47-49` |
| [`fetchImportableSessions`](#interface-fetchImportableSessions) | function | ×1 | ×1 | Interactive Pi and OMP session files not imported yet, newest first. | `src/frontend/lib/client/api/threads.ts:113-115` |
| [`fetchSideQuestions`](#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:236-239` |
| [`fetchThread`](#interface-fetchThread) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:64-66` |
| [`fetchThreadCheckpoints`](#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/client/api/threads.ts:175-177` |
| [`fetchThreadCommands`](#interface-fetchThreadCommands) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:155-159` |
| [`fetchThreadContextBreakdown`](#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:211-213` |
| [`fetchThreadPending`](#interface-fetchThreadPending) | function | ×1 | ×1 | The messages waiting for delivery, oldest first; 409 when the harness has neither steer nor queue. | `src/frontend/lib/client/api/threads.ts:206-208` |
| [`fetchThreadSecrets`](#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:247-251` |
| [`fetchThreadToolStatus`](#interface-fetchThreadToolStatus) | function | ×1 | ×1 | The tool-server status lines set now on the thread. | `src/frontend/lib/client/api/threads.ts:216-221` |
| [`fetchThreadUiParts`](#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/client/api/threads.ts:267-272` |
| [`fetchThreadUsage`](#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:274-277` |
| [`forkThread`](#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/api/threads.ts:224-227` |
| [`importSession`](#interface-importSession) | function | ×1 | ×2 | The session file's thread, imported now when it was not yet; registered to the current user. | `src/frontend/lib/client/api/threads.ts:118-120` |
| [`injectThreadContext`](#interface-injectThreadContext) | function | ×1 | ×1 | Context the next turn sees, not a user message. | `src/frontend/lib/client/api/threads.ts:170-172` |
| [`postSideQuestion`](#interface-postSideQuestion) | function | ×1 | ×1 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:230-233` |
| [`postThread`](#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/client/api/threads.ts:56-58` |
| [`putThreadModel`](#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:139-141` |
| [`removeThreadTurn`](#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a non-dry… | `src/frontend/lib/client/api/threads.ts:198-203` |
| [`rewindThread`](#interface-rewindThread) | function | ×1 | ×1 | Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done; the… | `src/frontend/lib/client/api/threads.ts:183-185` |
| [`runThreadCommand`](#interface-runThreadCommand) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:161-163` |
| [`runThreadShell`](#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/client/api/threads.ts:130-133` |
| [`threadImageUrl`](#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/client/api/threads.ts:42-45` |
| [`ThreadShellRun`](#interface-ThreadShellRun) | type | ×0 | ×0 | A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. | `src/frontend/lib/client/api/threads.ts:127` |
| [`fetchThreadContextUsage`](#interface-fetchThreadContextUsage) | function | ×0 | ×0 |  | `src/frontend/lib/client/api/threads.ts:241-244` |
| [`withImagesOnApiBase`](#interface-withImagesOnApiBase) | function | ×0 | ×0 | Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin… | `src/frontend/lib/client/api/threads.ts:88-96` |

<a id="interface-ThreadListFilter"></a>

**`ThreadListFilter`** · `src/frontend/lib/client/api/threads.ts:16-19` · interface · ×4 files · ×9 uses

```ts
export interface ThreadListFilter
```

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/client/api/threads.ts:69-73` · function · ×4 files · ×4 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, signal?: AbortSignal): Promise<TranscriptItem[]>
```

The whole persisted transcript, oldest first.

<a id="interface-sendToThread"></a>

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:122-124` · function · ×4 files · ×4 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:147-149` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:99-103` · function · ×3 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/client/api/threads.ts:106-110` · function · ×3 files · ×3 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:151-153` · function · ×2 files · ×2 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/client/api/threads.ts:51-53` · function · ×2 files · ×2 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

<a id="interface-interruptThread"></a>

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:135-137` · function · ×2 files · ×2 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/client/api/threads.ts:143-145` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/client/api/threads.ts:60-62` · function · ×2 files · ×2 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

<a id="interface-LegacySessionItems"></a>

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:75-79` · interface · ×1 files · ×1 uses

```ts
export interface LegacySessionItems
```

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/client/api/threads.ts:22` · type · ×1 files · ×1 uses

```ts
export type NewThread
```

A new thread; `role` names a role file, absent for a plain coding thread.

<a id="interface-RemoveTurnOptions"></a>

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:187-192` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

<a id="interface-answerThreadDialog"></a>

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:165-167` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

<a id="interface-answerThreadSecret"></a>

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:256-260` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

<a id="interface-declineThreadSecret"></a>

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:262-264` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

<a id="interface-fetchHarnessUsage"></a>

**`fetchHarnessUsage`** · `src/frontend/lib/client/api/threads.ts:280-282` · function · ×1 files · ×1 uses

```ts
export function fetchHarnessUsage(signal?: AbortSignal): Promise<HarnessUsage[]>
```

Quota meters per harness that reports them.

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/client/api/threads.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

<a id="interface-fetchImportableSessions"></a>

**`fetchImportableSessions`** · `src/frontend/lib/client/api/threads.ts:113-115` · function · ×1 files · ×1 uses

```ts
export function fetchImportableSessions(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ImportableSession[]>
```

Interactive Pi and OMP session files not imported yet, newest first.

<a id="interface-fetchSideQuestions"></a>

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:236-239` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:64-66` · function · ×1 files · ×2 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

<a id="interface-fetchThreadCheckpoints"></a>

**`fetchThreadCheckpoints`** · `src/frontend/lib/client/api/threads.ts:175-177` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

<a id="interface-fetchThreadCommands"></a>

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:155-159` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

<a id="interface-fetchThreadContextBreakdown"></a>

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:211-213` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; 409 when the harness cannot tell.

<a id="interface-fetchThreadPending"></a>

**`fetchThreadPending`** · `src/frontend/lib/client/api/threads.ts:206-208` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPending(threadId: ThreadId, signal?: AbortSignal): Promise<PendingMessage[]>
```

The messages waiting for delivery, oldest first; 409 when the harness has neither steer nor queue.

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:247-251` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

<a id="interface-fetchThreadToolStatus"></a>

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/threads.ts:216-221` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadToolStatus(threadId: ThreadId, signal?: AbortSignal): Promise<ToolStatusLine[]>
```

The tool-server status lines set now on the thread.

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/threads.ts:267-272` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/client/api/threads.ts:274-277` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

<a id="interface-forkThread"></a>

**`forkThread`** · `src/frontend/lib/client/api/threads.ts:224-227` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

<a id="interface-importSession"></a>

**`importSession`** · `src/frontend/lib/client/api/threads.ts:118-120` · function · ×1 files · ×2 uses

```ts
export function importSession(sessionId: string): Promise<ThreadSummary>
```

The session file's thread, imported now when it was not yet; registered to the current user.

<a id="interface-injectThreadContext"></a>

**`injectThreadContext`** · `src/frontend/lib/client/api/threads.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function injectThreadContext(threadId: ThreadId, text: string): Promise<void>
```

Context the next turn sees, not a user message.

<a id="interface-postSideQuestion"></a>

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:230-233` · function · ×1 files · ×1 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/client/api/threads.ts:56-58` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-putThreadModel"></a>

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:139-141` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

<a id="interface-removeThreadTurn"></a>

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:198-203` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { dryRun = false, restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a
non-dry run the caller re-reads the items. 409 while a turn runs.

<a id="interface-rewindThread"></a>

**`rewindThread`** · `src/frontend/lib/client/api/threads.ts:183-185` · function · ×1 files · ×1 uses

```ts
export function rewindThread(threadId: ThreadId, checkpointId: CheckpointId, restoreFiles: boolean): Promise<void>
```

Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done;
the engine emits no item removal, so the caller re-reads the items.

<a id="interface-runThreadCommand"></a>

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:161-163` · function · ×1 files · ×1 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

<a id="interface-runThreadShell"></a>

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:130-133` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/client/api/threads.ts:42-45` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type.

<a id="interface-ThreadShellRun"></a>

**`ThreadShellRun`** · `src/frontend/lib/client/api/threads.ts:127` · type · ×0 files · ×0 uses

```ts
export type ThreadShellRun
```

A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout.

<a id="interface-fetchThreadContextUsage"></a>

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/threads.ts:241-244` · function · ×0 files · ×0 uses

```ts
export async function fetchThreadContextUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ContextUsage>
```

<a id="interface-withImagesOnApiBase"></a>

**`withImagesOnApiBase`** · `src/frontend/lib/client/api/threads.ts:88-96` · function · ×0 files · ×0 uses

```ts
export function withImagesOnApiBase(items: ThreadItem[]): ThreadItem[]
```

Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin differs.
