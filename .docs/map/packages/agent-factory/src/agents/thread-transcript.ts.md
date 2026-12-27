# `packages/agent-factory/src/agents/thread-transcript.ts`

Presents an agent engine thread as a Pi session, stored or while it runs, so readers handle both the same way.

Factory agents run as threads of the agent engine, which keeps its own transcript, while cost figures, views and statistics are written for Pi's session format, which sessions of earlier releases also have on disk. This module translates a thread on demand instead of copying it to disk. For a running thread it also delivers Pi's events as they happen, writes the run facts a Pi process would record itself and cancels the dialogs nobody could answer.

Consumes:
- Thread transcripts and model requests, paged and from a skipped position, turn results, status, session events and dialogs from the agent engine
- The session's file and its list of threads
- The run facts store and the tool failure log

Provides:
- All entries of a session, from its file, every thread and the questions asked outside turns, in time order
- One assistant message per model request with its usage, costs by kind, stop reason and times; calls a tool made itself are not messages
- A follower that delivers a run's events once each, in order, and records prices, context changes and failed tool calls, nested ones included
- The cancelling of every dialog an extension opens in a followed thread, also one opened before the follower attached, so its turn does not wait without end
- An answer from a session's last thread outside its conversation, or null so that the caller asks in a turn instead

Invariants:
- This is the one reader that covers a session's threads: reading only the file misses everything done in threads
- A thread's entries only grow at their end, since the task timeline counts them: an answer shows once its request exists, and entry times never go back
- An event's `at` is the time it stands for; a `turn_start` arrives only when its request ended
- A failed turn ends with an assistant error message, which the rate-limit check relies on
- A follower relies on the followed conversation only growing (no rewind): it reads on by the count of items and requests already read
- A follower's read position never passes an answer of the open turn whose request is not listed; such items are read again
- Status lines and notices are listed after the conversation's items and are left out of the read position
- Every question asked outside a turn of a factory session must have its usage recorded here, since no transcript holds that cost; a workspace's landing asks its thread by itself and records the cost on the workspace

State:
- `<session id>.btw.jsonl` in the session's folder: the usage of questions asked outside turns, append only
- In a follower, in memory: the read position, the last turn's last answer and message, undelivered messages and side items, known prices and context size

Facts:
- Without an engine, and when reading a thread fails `unavailable` (a connection made before the engine went down), only the file's entries are returned and the gap is not reported; a thread the engine lost is skipped the same way
- A follower treats the thread's last turn as open until it is handed that turn's result, so a handoff that turns a failed result into a completed one adds no error message
- A read spanning more than one turn lists the model requests a second time, so an ended turn's last request is not missed and delivered again later
- A follower attaching to an existing thread reads it whole without awaiting the earlier turns
- A message whose delivery failed is delivered again with the next read
- Prices are derived from costs by kind; a kind without tokens so far is written as 0 and the fact is written again once it has some
- A compaction is seen only live (`compacting` activity, then context usage 0); the stored transcript holds none
- A nested call's result is delivered before the message of the call that made it
- The events watch and the check of already open dialogs may both cancel one dialog; the engine's `not_found` for the second is ignored
- A follower must be closed, which records context changes no answer came after

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](tool-failures.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/scripts/measure-follow.ts`](../../scripts/measure-follow.ts.md)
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
| [`agentSessionEntries`](#interface-agentSessionEntries) | function | ×7 | ×11 | The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as message… | `packages/agent-factory/src/agents/thread-transcript.ts:289-308` |
| [`transcriptItems`](#interface-transcriptItems) | function | ×3 | ×3 | The thread's transcript items after the first `skip`, oldest first, over all their pages. | `packages/agent-factory/src/agents/thread-transcript.ts:44-52` |
| [`SERVER_TOOL_PREFIX`](#interface-SERVER_TOOL_PREFIX) | constant | ×2 | ×5 | How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi. | `packages/agent-factory/src/agents/thread-transcript.ts:39` |
| [`ThreadFollower`](#interface-ThreadFollower) | class | ×2 | ×5 | Follows a thread's runs, delivering their Pi events while they go on. | `packages/agent-factory/src/agents/thread-transcript.ts:473-617` |
| [`askThread`](#interface-askThread) | function | ×2 | ×2 | The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no… | `packages/agent-factory/src/agents/thread-transcript.ts:316-329` |
| [`bareToolName`](#interface-bareToolName) | constant | ×2 | ×3 |  | `packages/agent-factory/src/agents/thread-transcript.ts:99` |
| [`modelRequests`](#interface-modelRequests) | function | ×1 | ×1 | The model requests of the thread's conversation after the first `skip`, oldest first, over all their pages. | `packages/agent-factory/src/agents/thread-transcript.ts:178-186` |
| [`recordAskedUsage`](#interface-recordAskedUsage) | function | ×1 | ×1 | Counts what asking the session's thread outside its turns cost. | `packages/agent-factory/src/agents/thread-transcript.ts:332-337` |
| [`FollowOptions`](#interface-FollowOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/thread-transcript.ts:464-470` |
| [`FollowedAgent`](#interface-FollowedAgent) | type | ×0 | ×0 | Whom the run facts of a followed thread are about: the factory session, and the role and plan of its agent. | `packages/agent-factory/src/agents/thread-transcript.ts:366` |
| [`PiMessage`](#interface-PiMessage) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/thread-transcript.ts:54` |
| [`TurnMessage`](#interface-TurnMessage) | type | ×0 | ×0 | A message of a turn: when it ended (ms) and, on an answer of the model, the request behind it. | `packages/agent-factory/src/agents/thread-transcript.ts:57` |
| [`answeredMessages`](#interface-answeredMessages) | function | ×0 | ×0 | A turn's transcript items and model requests as Pi messages, oldest first. `items` may be a later part of the turn:… | `packages/agent-factory/src/agents/thread-transcript.ts:110-142` |

<a id="interface-agentSessionEntries"></a>

**`agentSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:289-308` · function · ×7 files · ×11 uses

```ts
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]>
```

The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
message entries. A file entry keeps its place before a thread message of the same time.

<a id="interface-transcriptItems"></a>

**`transcriptItems`** · `packages/agent-factory/src/agents/thread-transcript.ts:44-52` · function · ×3 files · ×3 uses

```ts
export async function transcriptItems(engine: Engine, thread: SessionId, skip = 0): Promise<TranscriptItem[]>
```

The thread's transcript items after the first `skip`, oldest first, over all their pages.

<a id="interface-SERVER_TOOL_PREFIX"></a>

**`SERVER_TOOL_PREFIX`** · `packages/agent-factory/src/agents/thread-transcript.ts:39` · constant · ×2 files · ×5 uses

```ts
export const SERVER_TOOL_PREFIX
```

How a thread's harness names a tool of the factory's tool server; events carry the bare name, as on Pi.

<a id="interface-ThreadFollower"></a>

**`ThreadFollower`** · `packages/agent-factory/src/agents/thread-transcript.ts:473-617` · class · ×2 files · ×5 uses

```ts
export class ThreadFollower
```

Follows a thread's runs, delivering their Pi events while they go on.

<a id="interface-askThread"></a>

**`askThread`** · `packages/agent-factory/src/agents/thread-transcript.ts:316-329` · function · ×2 files · ×2 uses

```ts
export async function askThread(engine: Engine, session: AgentSession, question: string, log: (line: string) => void): Promise<string | null>
```

The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no
thread or gives no answer: the caller then asks in a turn.

<a id="interface-bareToolName"></a>

**`bareToolName`** · `packages/agent-factory/src/agents/thread-transcript.ts:99` · constant · ×2 files · ×3 uses

```ts
export const bareToolName
```

<a id="interface-modelRequests"></a>

**`modelRequests`** · `packages/agent-factory/src/agents/thread-transcript.ts:178-186` · function · ×1 files · ×1 uses

```ts
export async function modelRequests(engine: Engine, thread: SessionId, skip = 0): Promise<ModelRequest[]>
```

The model requests of the thread's conversation after the first `skip`, oldest first, over all their pages.

<a id="interface-recordAskedUsage"></a>

**`recordAskedUsage`** · `packages/agent-factory/src/agents/thread-transcript.ts:332-337` · function · ×1 files · ×1 uses

```ts
export async function recordAskedUsage(session: AgentSession, modelId: string, usage: TurnUsage): Promise<void>
```

Counts what asking the session's thread outside its turns cost.

<a id="interface-FollowOptions"></a>

**`FollowOptions`** · `packages/agent-factory/src/agents/thread-transcript.ts:464-470` · interface · ×0 files · ×0 uses

```ts
export interface FollowOptions
```

<a id="interface-FollowedAgent"></a>

**`FollowedAgent`** · `packages/agent-factory/src/agents/thread-transcript.ts:366` · type · ×0 files · ×0 uses

```ts
export type FollowedAgent
```

Whom the run facts of a followed thread are about: the factory session, and the role and plan of its agent.

<a id="interface-PiMessage"></a>

**`PiMessage`** · `packages/agent-factory/src/agents/thread-transcript.ts:54` · type · ×0 files · ×0 uses

```ts
export type PiMessage
```

<a id="interface-TurnMessage"></a>

**`TurnMessage`** · `packages/agent-factory/src/agents/thread-transcript.ts:57` · type · ×0 files · ×0 uses

```ts
export type TurnMessage
```

A message of a turn: when it ended (ms) and, on an answer of the model, the request behind it.

<a id="interface-answeredMessages"></a>

**`answeredMessages`** · `packages/agent-factory/src/agents/thread-transcript.ts:110-142` · function · ×0 files · ×0 uses

```ts
export function answeredMessages(items: readonly TranscriptItem[], requests: readonly ModelRequest[], isOpen: boolean, model: string, toolNames: Map<string, string>): TurnMessage[]
```

A turn's transcript items and model requests as Pi messages, oldest first. `items` may be a later part of the turn:
`toolNames` then holds the calls of the earlier parts. An open turn ends before the first answer whose request has not
ended. `model`: of the answers no request tells of.
