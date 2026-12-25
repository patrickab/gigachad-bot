# `packages/agent-factory/src/agents/thread-transcript.ts`

Presents an agent engine thread as if it were a Pi session, so all readers handle both the same way.

Factory agents run either in Pi, which writes session files, or as threads of the agent engine, which keeps its own transcript. Cost figures and views are written for Pi's format; this module translates a thread on demand instead of copying it to disk. It also puts questions to a thread outside its conversation and records what they cost.

Consumes:
- Thread transcripts, turn results and status from the agent engine
- The session's file and its list of threads

Provides:
- All entries of a session, from its file, every thread and the questions asked outside turns, in time order
- The translation of one turn into Pi messages and events, with the factory's tools under their bare names
- An answer from a session's last thread outside its conversation, or null so that the caller asks in a turn instead

Invariants:
- This is the one reader that covers a session's threads: reading only the file, as the task flow does for the factory's own entries, misses everything done in threads
- A turn's usage sits on its first assistant message only, so sums count each turn once
- The last turn of a thread that reads as running is not awaited, so a view does not wait for it; a turn that starts between the status read and the transcript read is awaited
- A failed turn ends with an assistant error message, which the rate-limit check relies on
- Every question asked outside a turn of a factory session must have its usage recorded here, since no transcript holds that cost; a workspace's landing asks its thread by itself and records the cost on the workspace

State:
- `<session id>.btw.jsonl` in the session's folder: the usage of questions asked outside turns, append only

Facts:
- Without an engine, only the file's entries are returned and the gap is not reported; a thread the engine lost is skipped the same way
- A turn that reports tokens but no cost gets cost 0, not unknown
- The translated cost holds only a total, no split into input, cache read and cache write
- Only completed turns carry usage: a failed or interrupted turn's spending does not appear
- Reasoning and harness-native items are dropped

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentSessionEntries`](#interface-agentSessionEntries) | function | ×6 | ×8 | The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as message… | `packages/agent-factory/src/agents/thread-transcript.ts:97-109` |
| [`transcriptItems`](#interface-transcriptItems) | function | ×3 | ×4 | Every item of the thread's transcript, oldest first, over all its pages. | `packages/agent-factory/src/agents/thread-transcript.ts:34-43` |
| [`askThread`](#interface-askThread) | function | ×2 | ×2 | The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no… | `packages/agent-factory/src/agents/thread-transcript.ts:117-130` |
| [`piEvents`](#interface-piEvents) | function | ×2 | ×2 | Pi's events of `messages`: each one's `message_end`, a tool result's `tool_execution_end` before it. | `packages/agent-factory/src/agents/thread-transcript.ts:84-91` |
| [`piMessages`](#interface-piMessages) | function | ×2 | ×2 | A turn's transcript items as Pi messages: a user message, one assistant message per text or tool call, one tool result… | `packages/agent-factory/src/agents/thread-transcript.ts:58-81` |
| [`recordAskedUsage`](#interface-recordAskedUsage) | function | ×1 | ×1 | Counts what asking the session's thread outside its turns cost. | `packages/agent-factory/src/agents/thread-transcript.ts:133-138` |
| [`PiMessage`](#interface-PiMessage) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/thread-transcript.ts:45` |

<a id="interface-agentSessionEntries"></a>

**`agentSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:97-109` · function · ×6 files · ×8 uses

```ts
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]>
```

The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
message entries. A file entry keeps its place before a thread message of the same time.

<a id="interface-transcriptItems"></a>

**`transcriptItems`** · `packages/agent-factory/src/agents/thread-transcript.ts:34-43` · function · ×3 files · ×4 uses

```ts
export async function transcriptItems(engine: Engine, thread: SessionId): Promise<TranscriptItem[]>
```

Every item of the thread's transcript, oldest first, over all its pages.

<a id="interface-askThread"></a>

**`askThread`** · `packages/agent-factory/src/agents/thread-transcript.ts:117-130` · function · ×2 files · ×2 uses

```ts
export async function askThread(engine: Engine, session: AgentSession, question: string, log: (line: string) => void): Promise<string | null>
```

The text the session's last thread answers `question` with, outside its conversation; null, logged, when it has no
thread or gives no answer: the caller then asks in a turn.

<a id="interface-piEvents"></a>

**`piEvents`** · `packages/agent-factory/src/agents/thread-transcript.ts:84-91` · function · ×2 files · ×2 uses

```ts
export function piEvents(messages: readonly PiMessage[]): PiEvent[]
```

Pi's events of `messages`: each one's `message_end`, a tool result's `tool_execution_end` before it.

<a id="interface-piMessages"></a>

**`piMessages`** · `packages/agent-factory/src/agents/thread-transcript.ts:58-81` · function · ×2 files · ×2 uses

```ts
export function piMessages(items: readonly TranscriptItem[], result: TurnResult | null, model: string): PiMessage[]
```

A turn's transcript items as Pi messages: a user message, one assistant message per text or tool call, one tool
result per result, and for a failed turn an assistant error at its last item's time. `result`: null for a turn still
running.

<a id="interface-recordAskedUsage"></a>

**`recordAskedUsage`** · `packages/agent-factory/src/agents/thread-transcript.ts:133-138` · function · ×1 files · ×1 uses

```ts
export async function recordAskedUsage(session: AgentSession, modelId: string, usage: TurnUsage): Promise<void>
```

Counts what asking the session's thread outside its turns cost.

<a id="interface-PiMessage"></a>

**`PiMessage`** · `packages/agent-factory/src/agents/thread-transcript.ts:45` · type · ×0 files · ×0 uses

```ts
export type PiMessage
```
