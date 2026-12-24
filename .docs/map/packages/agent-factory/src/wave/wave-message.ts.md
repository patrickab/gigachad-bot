# `packages/agent-factory/src/wave/wave-message.ts`

Delivers a supervisor's message to a wave's orchestrator, answering its open question if it has one

The orchestrator is the agent that writes a wave's tasks towards a goal. The waves.message action comes through here: the message is stored on the wave's log and the wave is woken when its orchestrator can take a turn now.

Consumes:
- The wave's log, for its stage and the orchestrator's last unanswered question

Provides:
- The message on the log, and to the caller the question it answered, or none
- A measured waiting time for the orchestrator when the message answered a question

Invariants:
- The open question is read under the log lock, in the same step that appends the message
- Only a wave with a goal that has not ended takes messages

Facts:
- Only an orchestrating or building wave is poked; at any other stage the message waits for the orchestrator's next turn
- A failed poke is swallowed: the message is stored all the same
- The fold given under the lock holds no events, so the log is read again there

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`messageOrchestrator`](#interface-messageOrchestrator) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-message.ts:25-43` |

<a id="interface-messageOrchestrator"></a>

**`messageOrchestrator`** · `packages/agent-factory/src/wave/wave-message.ts:25-43` · function · ×1 files · ×1 uses

```ts
export async function messageOrchestrator(waveId: string, message: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView; question: string | null }>
```
