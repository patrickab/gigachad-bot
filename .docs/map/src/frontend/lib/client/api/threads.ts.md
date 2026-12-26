# `src/frontend/lib/client/api/threads.ts`

Backend calls for agent threads: start, send, interrupt, rewind, fork, read transcripts and answer requests.

An agent thread is one conversation with a coding agent. The other thread routes the browser uses are the workspace calls in `threadWorkspace.ts` and the socket and widget page addresses in `urls.ts`; features reach most calls of this file through the live state and hooks built on it.

Consumes:
- Backend routes under `/api/threads`
- Engine shapes that `lib/domain/threads.ts` derives from harness-bridge's contract, to which loosely typed answers are cast

Provides:
- The reads and commands of a thread, and the URL of an image in its transcript
- What a new thread in a folder, with or without a picked agent, starts on, and what an existing thread runs on now
- The usage dashboard's report and the user's skill library, which belong to no single thread

Invariants:
- After a rewind or a real turn removal the caller must read the items again: the engine announces no removed items

Facts:
- The archived filter is left out when false, so such a list holds archived and active threads alike
- 409 has several causes, among them a capability the thread's harness lacks (checkpoints, pending messages, context breakdown), a turn that still runs (turn removal), a waiting message the agent is just taking, a read-only import and an ended workspace
- 404 on a waiting message means it is gone from the queue
- A thread's configuration read fails with 404 or 400 once its agent was deleted or became invalid
- Images of legacy and imported histories come as bare `/api/...` paths and are put on the API base, since the desktop app's origin differs from the backend's
- A secret answer starting with `bw://` or `op://` is sent as a reference the backend resolves, never as the value itself
- Turn removal restores workspace files unless told otherwise
- Transcript items, history and context usage are cast without a check: a changed engine shape shows up only where it is used
- A side question is a hidden fork of the thread that thread lists do not show

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)
- [`src/frontend/lib/domain/usageReport.ts`](../../domain/usageReport.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sendToThread`](#interface-sendToThread) | function | ×7 | ×9 |  | `src/frontend/lib/client/api/threads.ts:142-144` |
| [`archiveThread`](#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:171-173` |
| [`deleteThread`](#interface-deleteThread) | function | ×3 | ×4 |  | `src/frontend/lib/client/api/threads.ts:175-177` |
| [`fetchThreadItems`](#interface-fetchThreadItems) | function | ×3 | ×4 |  | `src/frontend/lib/client/api/threads.ts:92-97` |
| [`interruptThread`](#interface-interruptThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:155-157` |
| [`ThreadListFilter`](#interface-ThreadListFilter) | interface | ×2 | ×5 |  | `src/frontend/lib/client/api/threads.ts:17-22` |
| [`fetchLegacySessionItems`](#interface-fetchLegacySessionItems) | function | ×2 | ×2 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/client/api/threads.ts:129-133` |
| [`fetchThreadBranches`](#interface-fetchThreadBranches) | function | ×2 | ×4 | The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. | `src/frontend/lib/client/api/threads.ts:57-59` |
| [`fetchThreadCommands`](#interface-fetchThreadCommands) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:179-183` |
| [`fetchThreadDefaults`](#interface-fetchThreadDefaults) | function | ×2 | ×3 | The harness, model and thinking a new coding thread in `cwd` starts on when created without a model. | `src/frontend/lib/client/api/threads.ts:52-54` |
| [`fetchThreadHistory`](#interface-fetchThreadHistory) | function | ×2 | ×2 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/client/api/threads.ts:136-140` |
| [`pinThread`](#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:163-165` |
| [`postSideQuestion`](#interface-postSideQuestion) | function | ×2 | ×2 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:259-262` |
| [`reportWidgetError`](#interface-reportWidgetError) | function | ×2 | ×2 | Hand a script error of a shown widget to the thread's agent, with the next message. | `src/frontend/lib/client/api/threads.ts:321-324` |
| [`LegacySessionItems`](#interface-LegacySessionItems) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:105-109` |
| [`NewThread`](#interface-NewThread) | type | ×1 | ×1 | A new thread; `role` names a role file, absent for a plain coding thread. | `src/frontend/lib/client/api/threads.ts:25` |
| [`RemoveTurnOptions`](#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:204-209` |
| [`ThreadItemsRange`](#interface-ThreadItemsRange) | interface | ×1 | ×1 | Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`,… | `src/frontend/lib/client/api/threads.ts:86-90` |
| [`answerThreadDialog`](#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:194-197` |
| [`answerThreadSecret`](#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/client/api/threads.ts:295-300` |
| [`declineThreadSecret`](#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:302-305` |
| [`fetchHarnesses`](#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:47-49` |
| [`fetchSideQuestions`](#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:265-268` |
| [`fetchSkills`](#interface-fetchSkills) | function | ×1 | ×1 | The user's skill library; it belongs to no thread. | `src/frontend/lib/client/api/threads.ts:186-188` |
| [`fetchThread`](#interface-fetchThread) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:74-76` |
| [`fetchThreadCheckpoints`](#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/client/api/threads.ts:200-202` |
| [`fetchThreadContextBreakdown`](#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:240-242` |
| [`fetchThreadContextUsage`](#interface-fetchThreadContextUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:280-283` |
| [`fetchThreadPending`](#interface-fetchThreadPending) | function | ×1 | ×1 | The messages waiting for delivery, oldest first; 409 when the harness has neither steer nor queue. | `src/frontend/lib/client/api/threads.ts:223-225` |
| [`fetchThreadSecrets`](#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:286-290` |
| [`fetchThreadToolStatus`](#interface-fetchThreadToolStatus) | function | ×1 | ×1 | The tool-server status lines set now on the thread. | `src/frontend/lib/client/api/threads.ts:245-250` |
| [`fetchThreadUiParts`](#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/client/api/threads.ts:308-313` |
| [`fetchThreadUsage`](#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:315-318` |
| [`fetchThreads`](#interface-fetchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:61-63` |
| [`fetchToolOutput`](#interface-fetchToolOutput) | function | ×1 | ×1 | The whole text of a tool output that the items carry shortened. | `src/frontend/lib/client/api/threads.ts:100-103` |
| [`fetchUsageReport`](#interface-fetchUsageReport) | function | ×1 | ×1 | The usage dashboard's report; `refresh` makes the backend read changed session files first instead of serving its last… | `src/frontend/lib/client/api/threads.ts:271-278` |
| [`forkThread`](#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/api/threads.ts:253-256` |
| [`postThread`](#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/client/api/threads.ts:66-68` |
| [`putThreadModel`](#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:159-161` |
| [`removeThreadTurn`](#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a non-dry… | `src/frontend/lib/client/api/threads.ts:215-220` |
| [`renameThread`](#interface-renameThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:167-169` |
| [`runThreadCommand`](#interface-runThreadCommand) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:190-192` |
| [`runThreadShell`](#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/client/api/threads.ts:150-153` |
| [`searchThreads`](#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:70-72` |
| [`steerThreadMessage`](#interface-steerThreadMessage) | function | ×1 | ×1 | Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. | `src/frontend/lib/client/api/threads.ts:234-237` |
| [`takeBackThreadMessage`](#interface-takeBackThreadMessage) | function | ×1 | ×2 | Take a waiting message off the queue and answer its content; 409 once the agent is taking it, 404 once it is gone. | `src/frontend/lib/client/api/threads.ts:228-231` |
| [`threadImageUrl`](#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/client/api/threads.ts:37-40` |
| [`threadThumbnailUrl`](#interface-threadThumbnailUrl) | function | ×1 | ×1 | URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's… | `src/frontend/lib/client/api/threads.ts:43-45` |
| [`ThreadItemsPage`](#interface-ThreadItemsPage) | interface | ×0 | ×0 | A page of the persisted transcript, oldest first. | `src/frontend/lib/client/api/threads.ts:79-83` |
| [`ThreadShellRun`](#interface-ThreadShellRun) | type | ×0 | ×0 | A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. | `src/frontend/lib/client/api/threads.ts:147` |
| [`withImagesOnApiBase`](#interface-withImagesOnApiBase) | function | ×0 | ×0 | Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin… | `src/frontend/lib/client/api/threads.ts:118-126` |

<a id="interface-sendToThread"></a>

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:142-144` · function · ×7 files · ×9 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:171-173` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:175-177` · function · ×3 files · ×4 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/client/api/threads.ts:92-97` · function · ×3 files · ×4 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, { signal, ...range }: ThreadItemsRange & { signal?: AbortSignal } = {}): Promise<ThreadItemsPage>
```

<a id="interface-interruptThread"></a>

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:155-157` · function · ×3 files · ×3 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

<a id="interface-ThreadListFilter"></a>

**`ThreadListFilter`** · `src/frontend/lib/client/api/threads.ts:17-22` · interface · ×2 files · ×5 uses

```ts
export interface ThreadListFilter
```

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:129-133` · function · ×2 files · ×2 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

<a id="interface-fetchThreadBranches"></a>

**`fetchThreadBranches`** · `src/frontend/lib/client/api/threads.ts:57-59` · function · ×2 files · ×4 uses

```ts
export function fetchThreadBranches(cwd: string, signal?: AbortSignal): Promise<ThreadBranches | null>
```

The branches a new thread in `cwd` can start from; null when it gets no workspace of its own.

<a id="interface-fetchThreadCommands"></a>

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:179-183` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

<a id="interface-fetchThreadDefaults"></a>

**`fetchThreadDefaults`** · `src/frontend/lib/client/api/threads.ts:52-54` · function · ×2 files · ×3 uses

```ts
export function fetchThreadDefaults(cwd: string, signal?: AbortSignal): Promise<ThreadDefaults>
```

The harness, model and thinking a new coding thread in `cwd` starts on when created without a model.

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/client/api/threads.ts:136-140` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/client/api/threads.ts:163-165` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

<a id="interface-postSideQuestion"></a>

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:259-262` · function · ×2 files · ×2 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

<a id="interface-reportWidgetError"></a>

**`reportWidgetError`** · `src/frontend/lib/client/api/threads.ts:321-324` · function · ×2 files · ×2 uses

```ts
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void>
```

Hand a script error of a shown widget to the thread's agent, with the next message.

<a id="interface-LegacySessionItems"></a>

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:105-109` · interface · ×1 files · ×1 uses

```ts
export interface LegacySessionItems
```

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/client/api/threads.ts:25` · type · ×1 files · ×1 uses

```ts
export type NewThread
```

A new thread; `role` names a role file, absent for a plain coding thread.

<a id="interface-RemoveTurnOptions"></a>

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:204-209` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

<a id="interface-ThreadItemsRange"></a>

**`ThreadItemsRange`** · `src/frontend/lib/client/api/threads.ts:86-90` · interface · ×1 files · ×1 uses

```ts
export interface ThreadItemsRange
```

Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`, or with `whole` to the first.

<a id="interface-answerThreadDialog"></a>

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:194-197` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

<a id="interface-answerThreadSecret"></a>

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:295-300` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

<a id="interface-declineThreadSecret"></a>

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:302-305` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/client/api/threads.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

<a id="interface-fetchSideQuestions"></a>

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:265-268` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

<a id="interface-fetchSkills"></a>

**`fetchSkills`** · `src/frontend/lib/client/api/threads.ts:186-188` · function · ×1 files · ×1 uses

```ts
export function fetchSkills(): Promise<SkillSummary[]>
```

The user's skill library; it belongs to no thread.

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:74-76` · function · ×1 files · ×2 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

<a id="interface-fetchThreadCheckpoints"></a>

**`fetchThreadCheckpoints`** · `src/frontend/lib/client/api/threads.ts:200-202` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

<a id="interface-fetchThreadContextBreakdown"></a>

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:240-242` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; 409 when the harness cannot tell.

<a id="interface-fetchThreadContextUsage"></a>

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/threads.ts:280-283` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadContextUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ContextUsage>
```

<a id="interface-fetchThreadPending"></a>

**`fetchThreadPending`** · `src/frontend/lib/client/api/threads.ts:223-225` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPending(threadId: ThreadId, signal?: AbortSignal): Promise<PendingMessage[]>
```

The messages waiting for delivery, oldest first; 409 when the harness has neither steer nor queue.

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:286-290` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

<a id="interface-fetchThreadToolStatus"></a>

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/threads.ts:245-250` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadToolStatus(threadId: ThreadId, signal?: AbortSignal): Promise<ToolStatusLine[]>
```

The tool-server status lines set now on the thread.

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/threads.ts:308-313` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/client/api/threads.ts:315-318` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/client/api/threads.ts:61-63` · function · ×1 files · ×1 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

<a id="interface-fetchToolOutput"></a>

**`fetchToolOutput`** · `src/frontend/lib/client/api/threads.ts:100-103` · function · ×1 files · ×1 uses

```ts
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string>
```

The whole text of a tool output that the items carry shortened.

<a id="interface-fetchUsageReport"></a>

**`fetchUsageReport`** · `src/frontend/lib/client/api/threads.ts:271-278` · function · ×1 files · ×1 uses

```ts
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport>
```

The usage dashboard's report; `refresh` makes the backend read changed session files first instead of serving its last refresh.

<a id="interface-forkThread"></a>

**`forkThread`** · `src/frontend/lib/client/api/threads.ts:253-256` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/client/api/threads.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-putThreadModel"></a>

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:159-161` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

<a id="interface-removeThreadTurn"></a>

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:215-220` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { dryRun = false, restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a
non-dry run the caller re-reads the items. 409 while a turn runs.

<a id="interface-renameThread"></a>

**`renameThread`** · `src/frontend/lib/client/api/threads.ts:167-169` · function · ×1 files · ×1 uses

```ts
export function renameThread(threadId: ThreadId, title: string): Promise<void>
```

<a id="interface-runThreadCommand"></a>

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:190-192` · function · ×1 files · ×1 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

<a id="interface-runThreadShell"></a>

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:150-153` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/client/api/threads.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

<a id="interface-steerThreadMessage"></a>

**`steerThreadMessage`** · `src/frontend/lib/client/api/threads.ts:234-237` · function · ×1 files · ×1 uses

```ts
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void>
```

Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`.

<a id="interface-takeBackThreadMessage"></a>

**`takeBackThreadMessage`** · `src/frontend/lib/client/api/threads.ts:228-231` · function · ×1 files · ×2 uses

```ts
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage>
```

Take a waiting message off the queue and answer its content; 409 once the agent is taking it, 404 once it is gone.

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/client/api/threads.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type.

<a id="interface-threadThumbnailUrl"></a>

**`threadThumbnailUrl`** · `src/frontend/lib/client/api/threads.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function threadThumbnailUrl(imageUrl: string): string
```

URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's density.

<a id="interface-ThreadItemsPage"></a>

**`ThreadItemsPage`** · `src/frontend/lib/client/api/threads.ts:79-83` · interface · ×0 files · ×0 uses

```ts
export interface ThreadItemsPage
```

A page of the persisted transcript, oldest first.

<a id="interface-ThreadShellRun"></a>

**`ThreadShellRun`** · `src/frontend/lib/client/api/threads.ts:147` · type · ×0 files · ×0 uses

```ts
export type ThreadShellRun
```

A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout.

<a id="interface-withImagesOnApiBase"></a>

**`withImagesOnApiBase`** · `src/frontend/lib/client/api/threads.ts:118-126` · function · ×0 files · ×0 uses

```ts
export function withImagesOnApiBase(items: ThreadItem[]): ThreadItem[]
```

Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin differs.
