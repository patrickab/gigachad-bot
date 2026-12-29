# `packages/agent-factory/src/wave/wave-message.ts`

Delivers what the owner or a supervisor says to a wave's orchestrator, answering its open question if it has one

The orchestrator is the agent that writes a wave's tasks towards a goal. The waves.message action comes through here: the text is stored in the wave's message pool, where the wave's runner fetches it for the orchestrator's next turn.

Consumes:
- The wave's log, for its stage and the orchestrator's newest open question
- The message pools' client, which stores the text as an answer or a plain message

Provides:
- The stored message, and to the caller the text of the question it answered, or none
- Who the message counts as from, `owner` or `supervisor`, by which the action's card says whether it starts a turn

Invariants:
- Only a wave with a goal that has not ended takes messages
- A call from a session is the supervisor's, one without a session the owner's
- It answers the newest question open in the log, the one the caller was shown, never an older one of the pools

Facts:
- The question is named by its id, so an answer that comes second is refused instead of stored as a plain message
- A question without an id is known to the log alone: the text is stored as a plain message even when a pool question is open, and the pool's kind closes the question in the log
- It pokes no wave and measures no wait: the tool server and `wave-questions.ts` do

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`messageOrchestrator`](#interface-messageOrchestrator) | function | ×1 | ×1 | `origin`: the calling session. `named`: the id of the question it answers. `question`: the text of the question the… | `packages/agent-factory/src/wave/wave-message.ts:20-40` |

<a id="interface-messageOrchestrator"></a>

**`messageOrchestrator`** · `packages/agent-factory/src/wave/wave-message.ts:20-40` · function · ×1 files · ×1 uses

```ts
export async function messageOrchestrator(waveId: string, message: string, origin: string | undefined, named?: string): Promise<{ wave: WaveView; question: string | null; author: "owner" | "supervisor" }>
```

`origin`: the calling session. `named`: the id of the question it answers. `question`: the text of the question the message answered, null when none was open.
