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
| [`sendToThread`](#interface-sendToThread) | function | ×5 | ×5 |  | `src/frontend/lib/client/api/threads.ts:121-123` |
| [`ThreadListFilter`](#interface-ThreadListFilter) | interface | ×4 | ×9 |  | `src/frontend/lib/client/api/threads.ts:15-18` |
| [`fetchThreadItems`](#interface-fetchThreadItems) | function | ×4 | ×4 | The whole persisted transcript, oldest first. | `src/frontend/lib/client/api/threads.ts:68-72` |
| [`archiveThread`](#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:146-148` |
| [`fetchLegacySessionItems`](#interface-fetchLegacySessionItems) | function | ×3 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/client/api/threads.ts:98-102` |
| [`fetchThreadHistory`](#interface-fetchThreadHistory) | function | ×3 | ×3 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/client/api/threads.ts:105-109` |
| [`deleteThread`](#interface-deleteThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:150-152` |
| [`fetchThreads`](#interface-fetchThreads) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:50-52` |
| [`interruptThread`](#interface-interruptThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:134-136` |
| [`pinThread`](#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:142-144` |
| [`LegacySessionItems`](#interface-LegacySessionItems) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:74-78` |
| [`NewThread`](#interface-NewThread) | type | ×1 | ×1 | A new thread; `role` names a role file, absent for a plain coding thread. | `src/frontend/lib/client/api/threads.ts:21` |
| [`answerThreadDialog`](#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:164-166` |
| [`answerThreadSecret`](#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/client/api/threads.ts:219-223` |
| [`declineThreadSecret`](#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:225-227` |
| [`fetchHarnessUsage`](#interface-fetchHarnessUsage) | function | ×1 | ×1 | Quota meters per harness that reports them. | `src/frontend/lib/client/api/threads.ts:243-245` |
| [`fetchHarnesses`](#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:46-48` |
| [`fetchImportableSessions`](#interface-fetchImportableSessions) | function | ×1 | ×1 | Interactive Pi and OMP session files not imported yet, newest first. | `src/frontend/lib/client/api/threads.ts:112-114` |
| [`fetchSideQuestions`](#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:199-202` |
| [`fetchThread`](#interface-fetchThread) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:63-65` |
| [`fetchThreadCheckpoints`](#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/client/api/threads.ts:174-176` |
| [`fetchThreadCommands`](#interface-fetchThreadCommands) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:154-158` |
| [`fetchThreadSecrets`](#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:210-214` |
| [`fetchThreadUiParts`](#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/client/api/threads.ts:230-235` |
| [`fetchThreadUsage`](#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:237-240` |
| [`forkThread`](#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/api/threads.ts:187-190` |
| [`importSession`](#interface-importSession) | function | ×1 | ×2 | The session file's thread, imported now when it was not yet; registered to the current user. | `src/frontend/lib/client/api/threads.ts:117-119` |
| [`injectThreadContext`](#interface-injectThreadContext) | function | ×1 | ×1 | Context the next turn sees, not a user message. | `src/frontend/lib/client/api/threads.ts:169-171` |
| [`postSideQuestion`](#interface-postSideQuestion) | function | ×1 | ×1 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:193-196` |
| [`postThread`](#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/client/api/threads.ts:55-57` |
| [`putThreadModel`](#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:138-140` |
| [`rewindThread`](#interface-rewindThread) | function | ×1 | ×1 | Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done; the… | `src/frontend/lib/client/api/threads.ts:182-184` |
| [`runThreadCommand`](#interface-runThreadCommand) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:160-162` |
| [`runThreadShell`](#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/client/api/threads.ts:129-132` |
| [`searchThreads`](#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:59-61` |
| [`threadImageUrl`](#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/client/api/threads.ts:41-44` |
| [`ThreadShellRun`](#interface-ThreadShellRun) | type | ×0 | ×0 | A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. | `src/frontend/lib/client/api/threads.ts:126` |
| [`fetchThreadContextUsage`](#interface-fetchThreadContextUsage) | function | ×0 | ×0 |  | `src/frontend/lib/client/api/threads.ts:204-207` |
| [`withImagesOnApiBase`](#interface-withImagesOnApiBase) | function | ×0 | ×0 | Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin… | `src/frontend/lib/client/api/threads.ts:87-95` |

<a id="interface-sendToThread"></a>

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:121-123` · function · ×5 files · ×5 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

<a id="interface-ThreadListFilter"></a>

**`ThreadListFilter`** · `src/frontend/lib/client/api/threads.ts:15-18` · interface · ×4 files · ×9 uses

```ts
export interface ThreadListFilter
```

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/client/api/threads.ts:68-72` · function · ×4 files · ×4 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, signal?: AbortSignal): Promise<TranscriptItem[]>
```

The whole persisted transcript, oldest first.

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:146-148` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:98-102` · function · ×3 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/client/api/threads.ts:105-109` · function · ×3 files · ×3 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:150-152` · function · ×2 files · ×2 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/client/api/threads.ts:50-52` · function · ×2 files · ×2 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

<a id="interface-interruptThread"></a>

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:134-136` · function · ×2 files · ×2 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/client/api/threads.ts:142-144` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

<a id="interface-LegacySessionItems"></a>

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:74-78` · interface · ×1 files · ×1 uses

```ts
export interface LegacySessionItems
```

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/client/api/threads.ts:21` · type · ×1 files · ×1 uses

```ts
export type NewThread
```

A new thread; `role` names a role file, absent for a plain coding thread.

<a id="interface-answerThreadDialog"></a>

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:164-166` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

<a id="interface-answerThreadSecret"></a>

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:219-223` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

<a id="interface-declineThreadSecret"></a>

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:225-227` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

<a id="interface-fetchHarnessUsage"></a>

**`fetchHarnessUsage`** · `src/frontend/lib/client/api/threads.ts:243-245` · function · ×1 files · ×1 uses

```ts
export function fetchHarnessUsage(signal?: AbortSignal): Promise<HarnessUsage[]>
```

Quota meters per harness that reports them.

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/client/api/threads.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

<a id="interface-fetchImportableSessions"></a>

**`fetchImportableSessions`** · `src/frontend/lib/client/api/threads.ts:112-114` · function · ×1 files · ×1 uses

```ts
export function fetchImportableSessions(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ImportableSession[]>
```

Interactive Pi and OMP session files not imported yet, newest first.

<a id="interface-fetchSideQuestions"></a>

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:199-202` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:63-65` · function · ×1 files · ×2 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

<a id="interface-fetchThreadCheckpoints"></a>

**`fetchThreadCheckpoints`** · `src/frontend/lib/client/api/threads.ts:174-176` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

<a id="interface-fetchThreadCommands"></a>

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:154-158` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:210-214` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/threads.ts:230-235` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/client/api/threads.ts:237-240` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

<a id="interface-forkThread"></a>

**`forkThread`** · `src/frontend/lib/client/api/threads.ts:187-190` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

<a id="interface-importSession"></a>

**`importSession`** · `src/frontend/lib/client/api/threads.ts:117-119` · function · ×1 files · ×2 uses

```ts
export function importSession(sessionId: string): Promise<ThreadSummary>
```

The session file's thread, imported now when it was not yet; registered to the current user.

<a id="interface-injectThreadContext"></a>

**`injectThreadContext`** · `src/frontend/lib/client/api/threads.ts:169-171` · function · ×1 files · ×1 uses

```ts
export function injectThreadContext(threadId: ThreadId, text: string): Promise<void>
```

Context the next turn sees, not a user message.

<a id="interface-postSideQuestion"></a>

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:193-196` · function · ×1 files · ×1 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/client/api/threads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-putThreadModel"></a>

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:138-140` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

<a id="interface-rewindThread"></a>

**`rewindThread`** · `src/frontend/lib/client/api/threads.ts:182-184` · function · ×1 files · ×1 uses

```ts
export function rewindThread(threadId: ThreadId, checkpointId: CheckpointId, restoreFiles: boolean): Promise<void>
```

Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done;
the engine emits no item removal, so the caller re-reads the items.

<a id="interface-runThreadCommand"></a>

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:160-162` · function · ×1 files · ×1 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

<a id="interface-runThreadShell"></a>

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:129-132` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/client/api/threads.ts:59-61` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/client/api/threads.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type.

<a id="interface-ThreadShellRun"></a>

**`ThreadShellRun`** · `src/frontend/lib/client/api/threads.ts:126` · type · ×0 files · ×0 uses

```ts
export type ThreadShellRun
```

A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout.

<a id="interface-fetchThreadContextUsage"></a>

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/threads.ts:204-207` · function · ×0 files · ×0 uses

```ts
export async function fetchThreadContextUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ContextUsage>
```

<a id="interface-withImagesOnApiBase"></a>

**`withImagesOnApiBase`** · `src/frontend/lib/client/api/threads.ts:87-95` · function · ×0 files · ×0 uses

```ts
export function withImagesOnApiBase(items: ThreadItem[]): ThreadItem[]
```

Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin differs.
