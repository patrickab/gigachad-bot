# `packages/agent-factory/src/agents/thread-transcript.ts`

Presents an agent engine thread as a Pi session, stored or while it runs, so readers handle both the same way.

Factory agents run as threads of the agent engine, which keeps its own transcript, while cost figures, views and statistics are written for Pi's session format, which sessions of earlier releases also have on disk. This module translates a thread on demand instead of copying it to disk. For a running thread it also delivers Pi's events as they happen, writes the run facts a Pi process would record itself and cancels the dialogs nobody could answer.

Consumes:
- Thread transcripts and model requests, paged and from a skipped position, turn results, status, session events and dialogs from the agent engine
- The engine's `handoff`, which asks a thread outside its conversation
- The session's file and its list of threads
- The run facts store and the tool failure log

Provides:
- All entries of a session, from its file, every thread and the questions asked outside turns, in time order
- One assistant message per model request with its usage, costs by kind, stop reason and times; calls a tool made itself are not messages
- A follower that delivers a run's events once each, in order, and records prices, context changes and failed tool calls, nested ones included
- The cancelling of every dialog an extension opens in a followed thread, also one opened before the follower attached, so its turn does not wait without end
- An answer from a session's last thread outside its conversation, as a value of a hand-over contract; null without a thread or an answer, logged where asking failed
- An activity marker per session, whose mtime tells readers in other processes that its threads had news: at the first news at once, then at most every 10 s, and once more when a run ends and when the follower closes
- A news file per session, written by the follower on the same occasions but at most once a second, for an app that watches it to show news at once (contract change-topics)

Invariants:
- This is the one reader that covers a session's threads: reading only the file misses everything done in threads
- A thread's entries only grow at their end, since the task timeline counts them: an answer shows once its request exists, and entry times never go back
- An event's `at` is the time it stands for; a `turn_start` arrives only when its request ended
- A failed turn ends with an assistant error message, which the rate-limit check relies on
- A follower relies on the followed conversation only growing (no rewind): it reads on by the count of items and requests already read
- A follower's read position never passes an answer of the open turn whose request is not listed; such items are read again
- Status lines and notices are listed after the conversation's items and are left out of the read position
- Every question asked outside a turn of a factory session must have its usage recorded here, since no transcript holds that cost; a workspace's landing asks its thread by itself and records the cost on the workspace
- The activity marker must stay slow: the session summary cache reads a thread anew after each change of it, so fast news goes to the news file only

State:
- `<session id>.btw.jsonl` in the session's folder: the usage of questions asked outside turns, append only
- In a follower, in memory: the read position, the last turn's last answer and message, undelivered messages and side items, known prices and context size
- `<factoryHome>/thread-activity/<session id>` and `<factoryHome>/thread-news/<session id>`: empty files; only their mtime counts

Facts:
- Without an engine, and when reading a thread fails `unavailable` (a connection made before the engine went down), only the file's entries are returned; `readSessionEntries` tells that gap, `agentSessionEntries` does not; a thread the engine lost is skipped and counts as no gap
- A follower treats the thread's last turn as open until it is handed that turn's result, so a handoff that turns a failed result into a completed one adds no error message
- A read spanning more than one turn lists the model requests a second time, so an ended turn's last request is not missed and delivered again later
- A follower attaching to an existing thread reads it whole without awaiting the earlier turns
- A message whose delivery failed is delivered again with the next read
- Prices are derived from costs by kind; a kind without tokens so far is written as 0 and the fact is written again once it has some
- A compaction is seen only live (`compacting` activity, then context usage 0); the stored transcript holds none
- A nested call's result is delivered before the message of the call that made it
- The events watch and the check of already open dialogs may both cancel one dialog; the engine's `not_found` for the second is ignored
- A follower must be closed, which records context changes no answer came after and writes both marker files a last time
- A killed runner writes no marker, so an unchanged one does not prove that a running thread had no news
- A question asked outside the conversation rewrites the activity marker only, not the news file
- A failed marker write is only logged
- A contract's value asked outside the conversation is returned as the engine gave it, typed by a cast

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](tool-failures.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/scripts/measure-follow.ts`](../../scripts/measure-follow.ts.md)
- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentSessionEntries`](#interface-agentSessionEntries) | function | ×7 | ×9 | The session's entries (`readSessionEntries`); its file's only while the engine is unreachable. | `packages/agent-factory/src/agents/thread-transcript.ts:293-295` |
| [`transcriptItems`](#interface-transcriptItems) | function | ×4 | ×4 | The thread's transcript items after the first `skip`, oldest first, over all their pages. | `packages/agent-factory/src/agents/thread-transcript.ts:51-59` |
| [`SERVER_TOOL_PREFIX`](#interface-SERVER_TOOL_PREFIX) | constant | ×2 | ×5 | How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi. | `packages/agent-factory/src/agents/thread-transcript.ts:46` |
| [`ThreadFollower`](#interface-ThreadFollower) | class | ×2 | ×5 | Follows a thread's runs, delivering their Pi events while they go on. | `packages/agent-factory/src/agents/thread-transcript.ts:538-698` |
| [`askThreadFor`](#interface-askThreadFor) | function | ×2 | ×2 | What the session's last thread answers `question` with outside its conversation, as a value of `contract`; null,… | `packages/agent-factory/src/agents/thread-transcript.ts:378-391` |
| [`bareToolName`](#interface-bareToolName) | constant | ×2 | ×4 |  | `packages/agent-factory/src/agents/thread-transcript.ts:106` |
| [`modelRequests`](#interface-modelRequests) | function | ×1 | ×1 | The model requests of the thread's conversation after the first `skip`, oldest first, over all their pages. | `packages/agent-factory/src/agents/thread-transcript.ts:185-193` |
| [`readSessionEntries`](#interface-readSessionEntries) | function | ×1 | ×1 | The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as message… | `packages/agent-factory/src/agents/thread-transcript.ts:302-322` |
| [`recordAskedUsage`](#interface-recordAskedUsage) | function | ×1 | ×1 | Counts what asking the session's thread outside its turns cost. | `packages/agent-factory/src/agents/thread-transcript.ts:394-400` |
| [`threadActivityPath`](#interface-threadActivityPath) | constant | ×1 | ×1 | The session's activity marker: an empty file whose mtime tells when its threads last had news. | `packages/agent-factory/src/agents/thread-transcript.ts:325` |
| [`FollowOptions`](#interface-FollowOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/thread-transcript.ts:527-535` |
| [`FollowedAgent`](#interface-FollowedAgent) | type | ×0 | ×0 | Whom the run facts of a followed thread are about: the factory session, and the role and plan of its agent. | `packages/agent-factory/src/agents/thread-transcript.ts:429` |
| [`PiMessage`](#interface-PiMessage) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/thread-transcript.ts:61` |
| [`TurnMessage`](#interface-TurnMessage) | type | ×0 | ×0 | A message of a turn: when it ended (ms) and, on an answer of the model, the request behind it. | `packages/agent-factory/src/agents/thread-transcript.ts:64` |
| [`answeredMessages`](#interface-answeredMessages) | function | ×0 | ×0 | A turn's transcript items and model requests as Pi messages, oldest first. `items` may be a later part of the turn:… | `packages/agent-factory/src/agents/thread-transcript.ts:117-149` |
| [`threadNewsPath`](#interface-threadNewsPath) | constant | ×0 | ×0 | The session's news file: as the activity marker, but rewritten soon enough for a page to show the news. | `packages/agent-factory/src/agents/thread-transcript.ts:328` |

<a id="interface-agentSessionEntries"></a>

**`agentSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:293-295` · function · ×7 files · ×9 uses

```ts
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]>
```

The session's entries (`readSessionEntries`); its file's only while the engine is unreachable.

<a id="interface-transcriptItems"></a>

**`transcriptItems`** · `packages/agent-factory/src/agents/thread-transcript.ts:51-59` · function · ×4 files · ×4 uses

```ts
export async function transcriptItems(engine: Engine, thread: SessionId, skip = 0): Promise<TranscriptItem[]>
```

The thread's transcript items after the first `skip`, oldest first, over all their pages.

<a id="interface-SERVER_TOOL_PREFIX"></a>

**`SERVER_TOOL_PREFIX`** · `packages/agent-factory/src/agents/thread-transcript.ts:46` · constant · ×2 files · ×5 uses

```ts
export const SERVER_TOOL_PREFIX
```

How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi.

<a id="interface-ThreadFollower"></a>

**`ThreadFollower`** · `packages/agent-factory/src/agents/thread-transcript.ts:538-698` · class · ×2 files · ×5 uses

```ts
export class ThreadFollower
```

Follows a thread's runs, delivering their Pi events while they go on.

<a id="interface-askThreadFor"></a>

**`askThreadFor`** · `packages/agent-factory/src/agents/thread-transcript.ts:378-391` · function · ×2 files · ×2 uses

```ts
export async function askThreadFor<T>(engine: Engine, session: AgentSession, contract: AgentContract<T>, question: string, log: (line: string) => void): Promise<T | null>
```

What the session's last thread answers `question` with outside its conversation, as a value of `contract`; null, logged, when it has no thread or gives no value that fits.

<a id="interface-bareToolName"></a>

**`bareToolName`** · `packages/agent-factory/src/agents/thread-transcript.ts:106` · constant · ×2 files · ×4 uses

```ts
export const bareToolName
```

<a id="interface-modelRequests"></a>

**`modelRequests`** · `packages/agent-factory/src/agents/thread-transcript.ts:185-193` · function · ×1 files · ×1 uses

```ts
export async function modelRequests(engine: Engine, thread: SessionId, skip = 0): Promise<ModelRequest[]>
```

The model requests of the thread's conversation after the first `skip`, oldest first, over all their pages.

<a id="interface-readSessionEntries"></a>

**`readSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:302-322` · function · ×1 files · ×1 uses

```ts
export async function readSessionEntries(session: AgentSession): Promise<{ entries: Entry[]; isComplete: boolean }>
```

The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
message entries. A file entry keeps its place before a thread message of the same time.
`isComplete`: false when the engine was unreachable, so that the threads' messages are missing.

<a id="interface-recordAskedUsage"></a>

**`recordAskedUsage`** · `packages/agent-factory/src/agents/thread-transcript.ts:394-400` · function · ×1 files · ×1 uses

```ts
export async function recordAskedUsage(session: AgentSession, modelId: string, usage: TurnUsage): Promise<void>
```

Counts what asking the session's thread outside its turns cost.

<a id="interface-threadActivityPath"></a>

**`threadActivityPath`** · `packages/agent-factory/src/agents/thread-transcript.ts:325` · constant · ×1 files · ×1 uses

```ts
export const threadActivityPath
```

The session's activity marker: an empty file whose mtime tells when its threads last had news.

<a id="interface-FollowOptions"></a>

**`FollowOptions`** · `packages/agent-factory/src/agents/thread-transcript.ts:527-535` · interface · ×0 files · ×0 uses

```ts
export interface FollowOptions
```

<a id="interface-FollowedAgent"></a>

**`FollowedAgent`** · `packages/agent-factory/src/agents/thread-transcript.ts:429` · type · ×0 files · ×0 uses

```ts
export type FollowedAgent
```

Whom the run facts of a followed thread are about: the factory session, and the role and plan of its agent.

<a id="interface-PiMessage"></a>

**`PiMessage`** · `packages/agent-factory/src/agents/thread-transcript.ts:61` · type · ×0 files · ×0 uses

```ts
export type PiMessage
```

<a id="interface-TurnMessage"></a>

**`TurnMessage`** · `packages/agent-factory/src/agents/thread-transcript.ts:64` · type · ×0 files · ×0 uses

```ts
export type TurnMessage
```

A message of a turn: when it ended (ms) and, on an answer of the model, the request behind it.

<a id="interface-answeredMessages"></a>

**`answeredMessages`** · `packages/agent-factory/src/agents/thread-transcript.ts:117-149` · function · ×0 files · ×0 uses

```ts
export function answeredMessages(items: readonly TranscriptItem[], requests: readonly ModelRequest[], isOpen: boolean, model: string, toolNames: Map<string, string>): TurnMessage[]
```

A turn's transcript items and model requests as Pi messages, oldest first. `items` may be a later part of the turn:
`toolNames` then holds the calls of the earlier parts. An open turn ends before the first answer whose request has not
ended. `model`: of the answers no request tells of.

<a id="interface-threadNewsPath"></a>

**`threadNewsPath`** · `packages/agent-factory/src/agents/thread-transcript.ts:328` · constant · ×0 files · ×0 uses

```ts
export const threadNewsPath
```

The session's news file: as the activity marker, but rewritten soon enough for a page to show the news.
