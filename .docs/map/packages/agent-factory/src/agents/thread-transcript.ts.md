# `packages/agent-factory/src/agents/thread-transcript.ts`

Maps an engine thread's transcript to Pi message shapes and merges it into a factory session's entries.

Uses connectEngine (no log) for views: getSession, transcript pages, awaitTurn per turn. Strips the mcp__factory__ tool-name prefix; a turn's usage (incl. costUsd, 0 when null) goes on its first assistant message.

Consumes:
- connectEngine
- Engine.getSession, transcript, awaitTurn
- sessionThreads from agent-runs.ts

Provides:
- transcriptItems, piMessages, piEvents, agentSessionEntries

Invariants:
- not_found thread yields no entries; the model id passed or SessionSummary.model must be <provider>/<id>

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
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentSessionEntries`](#interface-agentSessionEntries) | function | ×7 | ×9 | The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as message… | `packages/agent-factory/src/agents/thread-transcript.ts:92-103` |
| [`piEvents`](#interface-piEvents) | function | ×2 | ×2 | Pi's events of `messages`: each one's `message_end`, a tool result's `tool_execution_end` before it. | `packages/agent-factory/src/agents/thread-transcript.ts:79-86` |
| [`piMessages`](#interface-piMessages) | function | ×2 | ×2 | A turn's transcript items as Pi messages: a user message, one assistant message per text or tool call, one tool result… | `packages/agent-factory/src/agents/thread-transcript.ts:53-76` |
| [`transcriptItems`](#interface-transcriptItems) | function | ×2 | ×3 | Every item of the thread's transcript, oldest first, over all its pages. | `packages/agent-factory/src/agents/thread-transcript.ts:29-38` |
| [`PiMessage`](#interface-PiMessage) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/thread-transcript.ts:40` |

<a id="interface-agentSessionEntries"></a>

**`agentSessionEntries`** · `packages/agent-factory/src/agents/thread-transcript.ts:92-103` · function · ×7 files · ×9 uses

```ts
export async function agentSessionEntries(session: AgentSession): Promise<Entry[]>
```

The session's entries in Pi's shapes: its file's entries merged in time order with its threads' transcripts as
message entries. A file entry keeps its place before a thread message of the same time.

<a id="interface-piEvents"></a>

**`piEvents`** · `packages/agent-factory/src/agents/thread-transcript.ts:79-86` · function · ×2 files · ×2 uses

```ts
export function piEvents(messages: readonly PiMessage[]): PiEvent[]
```

Pi's events of `messages`: each one's `message_end`, a tool result's `tool_execution_end` before it.

<a id="interface-piMessages"></a>

**`piMessages`** · `packages/agent-factory/src/agents/thread-transcript.ts:53-76` · function · ×2 files · ×2 uses

```ts
export function piMessages(items: readonly TranscriptItem[], result: TurnResult | null, model: string): PiMessage[]
```

A turn's transcript items as Pi messages: a user message, one assistant message per text or tool call, one tool
result per result, and for a failed turn an assistant error at its last item's time. `result`: null for a turn still
running.

<a id="interface-transcriptItems"></a>

**`transcriptItems`** · `packages/agent-factory/src/agents/thread-transcript.ts:29-38` · function · ×2 files · ×3 uses

```ts
export async function transcriptItems(engine: Engine, thread: SessionId): Promise<TranscriptItem[]>
```

Every item of the thread's transcript, oldest first, over all its pages.

<a id="interface-PiMessage"></a>

**`PiMessage`** · `packages/agent-factory/src/agents/thread-transcript.ts:40` · type · ×0 files · ×0 uses

```ts
export type PiMessage
```
