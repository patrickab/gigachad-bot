# `packages/agent-factory/src/wave/scout-caller.ts`

Finds out on whose behalf a scout (a read-only exploring agent) is started: a wave, a plan, a task or a plain session.

A scout is started from a folder, and that folder's owner tells who asked. The answer decides which plan the scout belongs to and which wave's model overrides it runs with.

Consumes:
- The pi-slots (coders, workspaces) and the reading folders (orchestrators, reviewers, architects) with their owners
- Task and wave records, for the plan and the wave's overrides

Provides:
- The scout's caller, its plan's store and the overrides of the wave whose models it runs on

Invariants:
- The start directory must be a real path: only the pooled folders are resolved here
- It must stay above the agents layer, since it reads task and wave records

Facts:
- A folder in no owned pi-slot or reading folder, or in one a workspace or a scout owns, falls back to the calling session, without plan or overrides
- A removed wave does not fail the start: a scout of the wave then has neither plan nor overrides, a scout of its task keeps the task's plan
- A plan's scout gets no wave overrides

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](../pool/reading-folders.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scoutCallerOf`](#interface-scoutCallerOf) | function | ×1 | ×1 | The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models… | `packages/agent-factory/src/wave/scout-caller.ts:37-48` |

<a id="interface-scoutCallerOf"></a>

**`scoutCallerOf`** · `packages/agent-factory/src/wave/scout-caller.ts:37-48` · function · ×1 files · ×1 uses

```ts
export async function scoutCallerOf(dir: string, origin: string | undefined): Promise<{ caller: AgentCaller; plan: string | null; waveOverrides: WaveOverrides | null }>
```

The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models it runs on.
