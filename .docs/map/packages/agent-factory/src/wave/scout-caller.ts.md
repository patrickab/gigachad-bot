# `packages/agent-factory/src/wave/scout-caller.ts`

Who starts a scout (`scoutCallerOf`): the owner of the pi-slot folder it is started in (a wave, a plan, a task), else…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scoutCallerOf`](#interface-scoutCallerOf) | function | ×1 | ×1 | The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models… | `packages/agent-factory/src/wave/scout-caller.ts:30-41` |

<a id="interface-scoutCallerOf"></a>

**`scoutCallerOf`** · `packages/agent-factory/src/wave/scout-caller.ts:30-41` · function · ×1 files · ×1 uses

```ts
export async function scoutCallerOf(dir: string, origin: string | undefined): Promise<{ caller: AgentCaller; plan: string | null; waveOverrides: WaveOverrides | null }>
```

The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models it runs on.
