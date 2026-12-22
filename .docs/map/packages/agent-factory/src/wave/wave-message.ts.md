# `packages/agent-factory/src/wave/wave-message.ts`

`waves.message`: a message to a wave's orchestrator (`messageOrchestrator`), one `message` event on its log.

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
