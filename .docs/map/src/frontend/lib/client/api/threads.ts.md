# `src/frontend/lib/client/api/threads.ts`

Backend calls for agent threads: start, send, interrupt, rewind, fork, read transcripts and answer requests.

An agent thread is one conversation with a coding agent. The other thread routes the browser uses are the workspace calls in `threadWorkspace.ts` and the socket and widget page addresses in `urls.ts`; features reach most calls of this file through the live state and hooks built on it.

Consumes:
- Backend routes under `/api/threads`
- Engine shapes that `lib/domain/threads.ts` derives from harness-bridge's contract, to which loosely typed answers are cast

Provides:
- The reads and commands of a thread, and the URL of an image in its transcript
- The list of every listed thread, or of named ones only, where a thread the list does not show is left out
- A send with a message key, which can be repeated without the message arriving twice
- What a new thread in a folder, with or without a picked agent, starts on, and what an existing thread runs on now
- The usage dashboard's report and the user's skill library, which belong to no single thread

Invariants:
- After a rewind or a turn removal the caller must read the items again: the engine announces no removed items

Facts:
- A message key is accepted only in mode `prompt`; a repeat of a key the thread holds succeeds and changes nothing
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
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)
- [`src/frontend/lib/domain/usageReport.ts`](../../domain/usageReport.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sendToThread`](#interface-sendToThread) | function | ×7 | ×9 | Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice. | `src/frontend/lib/client/api/threads.ts:145-148` |
| [`fetchThreadBranches`](#interface-fetchThreadBranches) | function | ×4 | ×5 | The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. | `src/frontend/lib/client/api/threads.ts:51-53` |
| [`deleteThread`](#interface-deleteThread) | function | ×3 | ×4 |  | `src/frontend/lib/client/api/threads.ts:178-180` |
| [`interruptThread`](#interface-interruptThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:158-160` |
| [`archiveThread`](#interface-archiveThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:174-176` |
| [`fetchLegacySessionItems`](#interface-fetchLegacySessionItems) | function | ×2 | ×3 | The whole transcript of a Pi or OMP session file that is not a thread. `held`, the items of an earlier read, saves… | `src/frontend/lib/client/api/threads.ts:126-135` |
| [`fetchSessionLog`](#interface-fetchSessionLog) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:307-309` |
| [`fetchThread`](#interface-fetchThread) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:68-70` |
| [`fetchThreadCommands`](#interface-fetchThreadCommands) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:182-185` |
| [`fetchThreadDefaults`](#interface-fetchThreadDefaults) | function | ×2 | ×2 | The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a… | `src/frontend/lib/client/api/threads.ts:41-43` |
| [`fetchThreadHistory`](#interface-fetchThreadHistory) | function | ×2 | ×2 | An imported thread's history before the import, read from its original file. | `src/frontend/lib/client/api/threads.ts:138-142` |
| [`fetchThreadItems`](#interface-fetchThreadItems) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:86-91` |
| [`fetchThreadUsage`](#interface-fetchThreadUsage) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:321-323` |
| [`postSideQuestion`](#interface-postSideQuestion) | function | ×2 | ×2 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:245-247` |
| [`reportWidgetError`](#interface-reportWidgetError) | function | ×2 | ×2 | Hand a script error of a shown widget to the thread's agent with the next message. | `src/frontend/lib/client/api/threads.ts:326-329` |
| [`runThreadCommand`](#interface-runThreadCommand) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:192-194` |
| [`LegacySessionItems`](#interface-LegacySessionItems) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:99-103` |
| [`NewThread`](#interface-NewThread) | type | ×1 | ×1 | A new coding thread. | `src/frontend/lib/client/api/threads.ts:16` |
| [`RemoveTurnOptions`](#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:201-204` |
| [`ThreadItemsRange`](#interface-ThreadItemsRange) | interface | ×1 | ×1 | Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`,… | `src/frontend/lib/client/api/threads.ts:80-84` |
| [`answerThreadDialog`](#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:196-199` |
| [`answerThreadSecret`](#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422… | `src/frontend/lib/client/api/threads.ts:277-282` |
| [`approveThreadPasskey`](#interface-approveThreadPasskey) | function | ×1 | ×1 | Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now. | `src/frontend/lib/client/api/threads.ts:285-288` |
| [`declineThreadSecret`](#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:290-293` |
| [`fetchBriefings`](#interface-fetchBriefings) | function | ×1 | ×1 | The briefing of each session that has a report, by thread id. | `src/frontend/lib/client/api/threads.ts:302-305` |
| [`fetchHarnesses`](#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:36-38` |
| [`fetchSideQuestions`](#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:250-252` |
| [`fetchSkills`](#interface-fetchSkills) | function | ×1 | ×1 | The user's skill library; it belongs to no thread. | `src/frontend/lib/client/api/threads.ts:188-190` |
| [`fetchThreadConfiguration`](#interface-fetchThreadConfiguration) | function | ×1 | ×1 | What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid. | `src/frontend/lib/client/api/threads.ts:46-48` |
| [`fetchThreadContextBreakdown`](#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:234-236` |
| [`fetchThreadContextUsage`](#interface-fetchThreadContextUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:264-266` |
| [`fetchThreadPending`](#interface-fetchThreadPending) | function | ×1 | ×1 | The messages waiting for delivery, oldest first; rejects with ApiError 409 when the harness has neither steer nor queue. | `src/frontend/lib/client/api/threads.ts:217-219` |
| [`fetchThreadPlot`](#interface-fetchThreadPlot) | function | ×1 | ×1 | The figure of a plot the thread's agent showed, by the id of its part. | `src/frontend/lib/client/api/threads.ts:332-335` |
| [`fetchThreadSecrets`](#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:269-272` |
| [`fetchThreadToolStatus`](#interface-fetchThreadToolStatus) | function | ×1 | ×1 | The tool-server status lines set now on the thread. | `src/frontend/lib/client/api/threads.ts:239-242` |
| [`fetchThreadUiParts`](#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/client/api/threads.ts:296-299` |
| [`fetchThreads`](#interface-fetchThreads) | function | ×1 | ×1 | Every listed thread, or only `threadIds`; one the list does not show is left out of the answer. | `src/frontend/lib/client/api/threads.ts:56-58` |
| [`fetchToolOutput`](#interface-fetchToolOutput) | function | ×1 | ×1 | The whole text of a tool output that the items carry shortened. | `src/frontend/lib/client/api/threads.ts:94-97` |
| [`fetchUsageReport`](#interface-fetchUsageReport) | function | ×1 | ×1 | The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too. | `src/frontend/lib/client/api/threads.ts:255-262` |
| [`markReportsSeen`](#interface-markReportsSeen) | function | ×1 | ×1 | The user has read the reports up to the one made at `until`. | `src/frontend/lib/client/api/threads.ts:312-314` |
| [`pinThread`](#interface-pinThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:166-168` |
| [`postThread`](#interface-postThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:60-62` |
| [`putThreadModel`](#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:162-164` |
| [`rejectDecision`](#interface-rejectDecision) | function | ×1 | ×1 | Close an open decision without an answer; another question asked under its code meanwhile stays open. | `src/frontend/lib/client/api/threads.ts:317-319` |
| [`removeThreadTurn`](#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs. No event… | `src/frontend/lib/client/api/threads.ts:210-214` |
| [`renameThread`](#interface-renameThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:170-172` |
| [`runThreadShell`](#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message. | `src/frontend/lib/client/api/threads.ts:154-156` |
| [`searchThreads`](#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:64-66` |
| [`steerThreadMessage`](#interface-steerThreadMessage) | function | ×1 | ×1 | Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. | `src/frontend/lib/client/api/threads.ts:228-231` |
| [`takeBackThreadMessage`](#interface-takeBackThreadMessage) | function | ×1 | ×2 | Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404… | `src/frontend/lib/client/api/threads.ts:222-225` |
| [`threadImageUrl`](#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src. | `src/frontend/lib/client/api/threads.ts:26-29` |
| [`threadThumbnailUrl`](#interface-threadThumbnailUrl) | function | ×1 | ×1 | URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's… | `src/frontend/lib/client/api/threads.ts:32-34` |
| [`ThreadItemsPage`](#interface-ThreadItemsPage) | interface | ×0 | ×0 | A page of the persisted transcript, oldest first. | `src/frontend/lib/client/api/threads.ts:73-77` |
| [`ThreadShellRun`](#interface-ThreadShellRun) | type | ×0 | ×0 | A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. | `src/frontend/lib/client/api/threads.ts:151` |
| [`withImagesOnApiBase`](#interface-withImagesOnApiBase) | function | ×0 | ×0 | The items with image URLs that load in the desktop app too, whose origin is not the backend's. | `src/frontend/lib/client/api/threads.ts:112-120` |

<a id="interface-sendToThread"></a>

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:145-148` · function · ×7 files · ×9 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode, messageKey?: string): Promise<void>
```

Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice.

<a id="interface-fetchThreadBranches"></a>

**`fetchThreadBranches`** · `src/frontend/lib/client/api/threads.ts:51-53` · function · ×4 files · ×5 uses

```ts
export function fetchThreadBranches(cwd: string): Promise<ThreadBranches | null>
```

The branches a new thread in `cwd` can start from; null when it gets no workspace of its own.

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:178-180` · function · ×3 files · ×4 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

<a id="interface-interruptThread"></a>

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:158-160` · function · ×3 files · ×3 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:174-176` · function · ×2 files · ×2 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:126-135` · function · ×2 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, held: ThreadItem[] = []): Promise<LegacySessionItems>
```

The whole transcript of a Pi or OMP session file that is not a thread.
`held`, the items of an earlier read, saves sending those that can no longer change.

<a id="interface-fetchSessionLog"></a>

**`fetchSessionLog`** · `src/frontend/lib/client/api/threads.ts:307-309` · function · ×2 files · ×2 uses

```ts
export function fetchSessionLog(threadId: ThreadId, signal?: AbortSignal): Promise<SessionLog>
```

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:68-70` · function · ×2 files · ×3 uses

```ts
export function fetchThread(threadId: ThreadId): Promise<ThreadSummary>
```

<a id="interface-fetchThreadCommands"></a>

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:182-185` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId): Promise<ThreadCommand[]>
```

<a id="interface-fetchThreadDefaults"></a>

**`fetchThreadDefaults`** · `src/frontend/lib/client/api/threads.ts:41-43` · function · ×2 files · ×2 uses

```ts
export function fetchThreadDefaults(cwd: string, agent?: string | null): Promise<ThreadDefaults>
```

The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a model.

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/client/api/threads.ts:138-142` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file.

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/client/api/threads.ts:86-91` · function · ×2 files · ×3 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, { signal, ...range }: ThreadItemsRange & { signal?: AbortSignal } = {}): Promise<ThreadItemsPage>
```

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/client/api/threads.ts:321-323` · function · ×2 files · ×2 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

<a id="interface-postSideQuestion"></a>

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:245-247` · function · ×2 files · ×2 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

<a id="interface-reportWidgetError"></a>

**`reportWidgetError`** · `src/frontend/lib/client/api/threads.ts:326-329` · function · ×2 files · ×2 uses

```ts
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void>
```

Hand a script error of a shown widget to the thread's agent with the next message.

<a id="interface-runThreadCommand"></a>

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:192-194` · function · ×2 files · ×2 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

<a id="interface-LegacySessionItems"></a>

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:99-103` · interface · ×1 files · ×2 uses

```ts
export interface LegacySessionItems
```

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/client/api/threads.ts:16` · type · ×1 files · ×1 uses

```ts
export type NewThread
```

A new coding thread.

<a id="interface-RemoveTurnOptions"></a>

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:201-204` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

<a id="interface-ThreadItemsRange"></a>

**`ThreadItemsRange`** · `src/frontend/lib/client/api/threads.ts:80-84` · interface · ×1 files · ×1 uses

```ts
export interface ThreadItemsRange
```

Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`, or with `whole` to the first.

<a id="interface-answerThreadDialog"></a>

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:196-199` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

<a id="interface-answerThreadSecret"></a>

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:277-282` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422 and the reason when refused.

<a id="interface-approveThreadPasskey"></a>

**`approveThreadPasskey`** · `src/frontend/lib/client/api/threads.ts:285-288` · function · ×1 files · ×1 uses

```ts
export function approveThreadPasskey(threadId: ThreadId, requestId: string, approval: PasskeyApprovalAnswer): Promise<void>
```

Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now.

<a id="interface-declineThreadSecret"></a>

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:290-293` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

<a id="interface-fetchBriefings"></a>

**`fetchBriefings`** · `src/frontend/lib/client/api/threads.ts:302-305` · function · ×1 files · ×1 uses

```ts
export async function fetchBriefings(signal?: AbortSignal): Promise<Record<ThreadId, Briefing>>
```

The briefing of each session that has a report, by thread id.

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/client/api/threads.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

<a id="interface-fetchSideQuestions"></a>

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:250-252` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

<a id="interface-fetchSkills"></a>

**`fetchSkills`** · `src/frontend/lib/client/api/threads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function fetchSkills(): Promise<SkillSummary[]>
```

The user's skill library; it belongs to no thread.

<a id="interface-fetchThreadConfiguration"></a>

**`fetchThreadConfiguration`** · `src/frontend/lib/client/api/threads.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function fetchThreadConfiguration(threadId: ThreadId): Promise<ThreadConfiguration>
```

What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid.

<a id="interface-fetchThreadContextBreakdown"></a>

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:234-236` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell.

<a id="interface-fetchThreadContextUsage"></a>

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/threads.ts:264-266` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadContextUsage(threadId: ThreadId): Promise<ContextUsage>
```

<a id="interface-fetchThreadPending"></a>

**`fetchThreadPending`** · `src/frontend/lib/client/api/threads.ts:217-219` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPending(threadId: ThreadId): Promise<PendingMessage[]>
```

The messages waiting for delivery, oldest first; rejects with ApiError 409 when the harness has neither steer nor queue.

<a id="interface-fetchThreadPlot"></a>

**`fetchThreadPlot`** · `src/frontend/lib/client/api/threads.ts:332-335` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure>
```

The figure of a plot the thread's agent showed, by the id of its part.

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:269-272` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

<a id="interface-fetchThreadToolStatus"></a>

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/threads.ts:239-242` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadToolStatus(threadId: ThreadId): Promise<ToolStatusLine[]>
```

The tool-server status lines set now on the thread.

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/threads.ts:296-299` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/client/api/threads.ts:56-58` · function · ×1 files · ×1 uses

```ts
export function fetchThreads(threadIds?: ThreadId[], signal?: AbortSignal): Promise<ThreadSummary[]>
```

Every listed thread, or only `threadIds`; one the list does not show is left out of the answer.

<a id="interface-fetchToolOutput"></a>

**`fetchToolOutput`** · `src/frontend/lib/client/api/threads.ts:94-97` · function · ×1 files · ×1 uses

```ts
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string>
```

The whole text of a tool output that the items carry shortened.

<a id="interface-fetchUsageReport"></a>

**`fetchUsageReport`** · `src/frontend/lib/client/api/threads.ts:255-262` · function · ×1 files · ×1 uses

```ts
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport>
```

The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too.

<a id="interface-markReportsSeen"></a>

**`markReportsSeen`** · `src/frontend/lib/client/api/threads.ts:312-314` · function · ×1 files · ×1 uses

```ts
export async function markReportsSeen(threadId: ThreadId, until: string): Promise<void>
```

The user has read the reports up to the one made at `until`.

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/client/api/threads.ts:166-168` · function · ×1 files · ×1 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/client/api/threads.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

<a id="interface-putThreadModel"></a>

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:162-164` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

<a id="interface-rejectDecision"></a>

**`rejectDecision`** · `src/frontend/lib/client/api/threads.ts:317-319` · function · ×1 files · ×1 uses

```ts
export async function rejectDecision(threadId: ThreadId, { code, askedAt }: Pick<SessionDecision, "code" | "askedAt">): Promise<void>
```

Close an open decision without an answer; another question asked under its code meanwhile stays open.

<a id="interface-removeThreadTurn"></a>

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:210-214` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs.
No event announces the removed items: read the items again afterwards.

<a id="interface-renameThread"></a>

**`renameThread`** · `src/frontend/lib/client/api/threads.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function renameThread(threadId: ThreadId, title: string): Promise<void>
```

<a id="interface-runThreadShell"></a>

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:154-156` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message.

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/client/api/threads.ts:64-66` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

<a id="interface-steerThreadMessage"></a>

**`steerThreadMessage`** · `src/frontend/lib/client/api/threads.ts:228-231` · function · ×1 files · ×1 uses

```ts
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void>
```

Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`.

<a id="interface-takeBackThreadMessage"></a>

**`takeBackThreadMessage`** · `src/frontend/lib/client/api/threads.ts:222-225` · function · ×1 files · ×2 uses

```ts
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage>
```

Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404 once it is gone.

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/client/api/threads.ts:26-29` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src.

<a id="interface-threadThumbnailUrl"></a>

**`threadThumbnailUrl`** · `src/frontend/lib/client/api/threads.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function threadThumbnailUrl(imageUrl: string): string
```

URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's density.

<a id="interface-ThreadItemsPage"></a>

**`ThreadItemsPage`** · `src/frontend/lib/client/api/threads.ts:73-77` · interface · ×0 files · ×0 uses

```ts
export interface ThreadItemsPage
```

A page of the persisted transcript, oldest first.

<a id="interface-ThreadShellRun"></a>

**`ThreadShellRun`** · `src/frontend/lib/client/api/threads.ts:151` · type · ×0 files · ×0 uses

```ts
export type ThreadShellRun
```

A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout.

<a id="interface-withImagesOnApiBase"></a>

**`withImagesOnApiBase`** · `src/frontend/lib/client/api/threads.ts:112-120` · function · ×0 files · ×0 uses

```ts
export function withImagesOnApiBase(items: ThreadItem[]): ThreadItem[]
```

The items with image URLs that load in the desktop app too, whose origin is not the backend's.
