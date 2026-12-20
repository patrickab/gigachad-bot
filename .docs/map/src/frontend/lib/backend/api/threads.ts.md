# `src/frontend/lib/backend/api/threads.ts`

Agent-thread routes (`backend/routes/threads.py`, contract threads-http-api): the only browser code that knows their…

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/config.ts`](../config.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sendToThread`](#interface-sendToThread) | function | ×5 | ×5 |  | `src/frontend/lib/backend/api/threads.ts:116-118` |
| [`fetchThreadItems`](#interface-fetchThreadItems) | function | ×4 | ×4 | The whole persisted transcript, oldest first. | `src/frontend/lib/backend/api/threads.ts:64-67` |
| [`archiveThread`](#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/threads.ts:144-146` |
| [`fetchLegacySessionItems`](#interface-fetchLegacySessionItems) | function | ×3 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/backend/api/threads.ts:93-97` |
| [`fetchThreadHistory`](#interface-fetchThreadHistory) | function | ×3 | ×3 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/backend/api/threads.ts:100-103` |
| [`ThreadListFilter`](#interface-ThreadListFilter) | interface | ×2 | ×7 |  | `src/frontend/lib/backend/api/threads.ts:11-14` |
| [`deleteThread`](#interface-deleteThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:148-150` |
| [`fetchThreads`](#interface-fetchThreads) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:46-48` |
| [`interruptThread`](#interface-interruptThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:132-134` |
| [`pinThread`](#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:140-142` |
| [`LegacySessionItems`](#interface-LegacySessionItems) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:69-73` |
| [`NewThread`](#interface-NewThread) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:16-22` |
| [`answerThreadDialog`](#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:160-162` |
| [`answerThreadSecret`](#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/backend/api/threads.ts:210-214` |
| [`declineThreadSecret`](#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:216-218` |
| [`fetchHarnessUsage`](#interface-fetchHarnessUsage) | function | ×1 | ×1 | Quota meters per harness that reports them. | `src/frontend/lib/backend/api/threads.ts:233-235` |
| [`fetchHarnesses`](#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:42-44` |
| [`fetchImportableSessions`](#interface-fetchImportableSessions) | function | ×1 | ×1 | Interactive Pi and OMP session files not imported yet, newest first. | `src/frontend/lib/backend/api/threads.ts:106-109` |
| [`fetchSideQuestions`](#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/backend/api/threads.ts:193-195` |
| [`fetchThread`](#interface-fetchThread) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:59-61` |
| [`fetchThreadCheckpoints`](#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/backend/api/threads.ts:170-172` |
| [`fetchThreadCommands`](#interface-fetchThreadCommands) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:152-154` |
| [`fetchThreadSecrets`](#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/backend/api/threads.ts:202-205` |
| [`fetchThreadUiParts`](#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/backend/api/threads.ts:221-226` |
| [`fetchThreadUsage`](#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:228-230` |
| [`forkThread`](#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:183-185` |
| [`importSession`](#interface-importSession) | function | ×1 | ×2 | The session file's thread, imported now when it was not yet; registered to the current user. | `src/frontend/lib/backend/api/threads.ts:112-114` |
| [`injectThreadContext`](#interface-injectThreadContext) | function | ×1 | ×1 | Context the next turn sees, not a user message. | `src/frontend/lib/backend/api/threads.ts:165-167` |
| [`postSideQuestion`](#interface-postSideQuestion) | function | ×1 | ×1 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/backend/api/threads.ts:188-190` |
| [`postThread`](#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:51-53` |
| [`putThreadModel`](#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:136-138` |
| [`rewindThread`](#interface-rewindThread) | function | ×1 | ×1 | Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done; the… | `src/frontend/lib/backend/api/threads.ts:178-180` |
| [`runThreadCommand`](#interface-runThreadCommand) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:156-158` |
| [`runThreadShell`](#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/backend/api/threads.ts:128-130` |
| [`searchThreads`](#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:55-57` |
| [`threadImageUrl`](#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/backend/api/threads.ts:37-40` |
| [`ThreadShellRun`](#interface-ThreadShellRun) | interface | ×0 | ×0 | A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. | `src/frontend/lib/backend/api/threads.ts:121-125` |
| [`fetchThreadContextUsage`](#interface-fetchThreadContextUsage) | function | ×0 | ×0 |  | `src/frontend/lib/backend/api/threads.ts:197-199` |
| [`withImagesOnApiBase`](#interface-withImagesOnApiBase) | function | ×0 | ×0 | Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin… | `src/frontend/lib/backend/api/threads.ts:82-90` |

<a id="interface-sendToThread"></a>

**`sendToThread`** · `src/frontend/lib/backend/api/threads.ts:116-118` · function · ×5 files · ×5 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/backend/api/threads.ts:64-67` · function · ×4 files · ×4 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, signal?: AbortSignal): Promise<TranscriptItem[]>
```

The whole persisted transcript, oldest first.

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/backend/api/threads.ts:144-146` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:93-97` · function · ×3 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/threads.ts:100-103` · function · ×3 files · ×3 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

<a id="interface-ThreadListFilter"></a>

**`ThreadListFilter`** · `src/frontend/lib/backend/api/threads.ts:11-14` · interface · ×2 files · ×7 uses

```ts
export interface ThreadListFilter
```

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/backend/api/threads.ts:148-150` · function · ×2 files · ×2 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/backend/api/threads.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

<a id="interface-interruptThread"></a>

**`interruptThread`** · `src/frontend/lib/backend/api/threads.ts:132-134` · function · ×2 files · ×2 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/backend/api/threads.ts:140-142` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

<a id="interface-LegacySessionItems"></a>

**`LegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:69-73` · interface · ×1 files · ×1 uses

```ts
export interface LegacySessionItems
```

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/backend/api/threads.ts:16-22` · interface · ×1 files · ×1 uses

```ts
export interface NewThread
```

<a id="interface-answerThreadDialog"></a>

**`answerThreadDialog`** · `src/frontend/lib/backend/api/threads.ts:160-162` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

<a id="interface-answerThreadSecret"></a>

**`answerThreadSecret`** · `src/frontend/lib/backend/api/threads.ts:210-214` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

<a id="interface-declineThreadSecret"></a>

**`declineThreadSecret`** · `src/frontend/lib/backend/api/threads.ts:216-218` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

<a id="interface-fetchHarnessUsage"></a>

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/threads.ts:233-235` · function · ×1 files · ×1 uses

```ts
export function fetchHarnessUsage(signal?: AbortSignal): Promise<HarnessUsage[]>
```

Quota meters per harness that reports them.

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/backend/api/threads.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

<a id="interface-fetchImportableSessions"></a>

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/threads.ts:106-109` · function · ×1 files · ×1 uses

```ts
export function fetchImportableSessions(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ImportableSession[]>
```

Interactive Pi and OMP session files not imported yet, newest first.

<a id="interface-fetchSideQuestions"></a>

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/threads.ts:193-195` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/backend/api/threads.ts:59-61` · function · ×1 files · ×2 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

<a id="interface-fetchThreadCheckpoints"></a>

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/threads.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

<a id="interface-fetchThreadCommands"></a>

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/threads.ts:152-154` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/threads.ts:202-205` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/threads.ts:221-226` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/threads.ts:228-230` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

<a id="interface-forkThread"></a>

**`forkThread`** · `src/frontend/lib/backend/api/threads.ts:183-185` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

<a id="interface-importSession"></a>

**`importSession`** · `src/frontend/lib/backend/api/threads.ts:112-114` · function · ×1 files · ×2 uses

```ts
export function importSession(sessionId: string): Promise<ThreadSummary>
```

The session file's thread, imported now when it was not yet; registered to the current user.

<a id="interface-injectThreadContext"></a>

**`injectThreadContext`** · `src/frontend/lib/backend/api/threads.ts:165-167` · function · ×1 files · ×1 uses

```ts
export function injectThreadContext(threadId: ThreadId, text: string): Promise<void>
```

Context the next turn sees, not a user message.

<a id="interface-postSideQuestion"></a>

**`postSideQuestion`** · `src/frontend/lib/backend/api/threads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/backend/api/threads.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-putThreadModel"></a>

**`putThreadModel`** · `src/frontend/lib/backend/api/threads.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

<a id="interface-rewindThread"></a>

**`rewindThread`** · `src/frontend/lib/backend/api/threads.ts:178-180` · function · ×1 files · ×1 uses

```ts
export function rewindThread(threadId: ThreadId, checkpointId: CheckpointId, restoreFiles: boolean): Promise<void>
```

Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done;
the engine emits no item removal, so the caller re-reads the items.

<a id="interface-runThreadCommand"></a>

**`runThreadCommand`** · `src/frontend/lib/backend/api/threads.ts:156-158` · function · ×1 files · ×1 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

<a id="interface-runThreadShell"></a>

**`runThreadShell`** · `src/frontend/lib/backend/api/threads.ts:128-130` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/backend/api/threads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/backend/api/threads.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type.

<a id="interface-ThreadShellRun"></a>

**`ThreadShellRun`** · `src/frontend/lib/backend/api/threads.ts:121-125` · interface · ×0 files · ×0 uses

```ts
export interface ThreadShellRun
```

A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout.

<a id="interface-fetchThreadContextUsage"></a>

**`fetchThreadContextUsage`** · `src/frontend/lib/backend/api/threads.ts:197-199` · function · ×0 files · ×0 uses

```ts
export function fetchThreadContextUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ContextUsage>
```

<a id="interface-withImagesOnApiBase"></a>

**`withImagesOnApiBase`** · `src/frontend/lib/backend/api/threads.ts:82-90` · function · ×0 files · ×0 uses

```ts
export function withImagesOnApiBase(items: ThreadItem[]): ThreadItem[]
```

Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin differs.
