# `packages/agent-factory/src/pool/agent-usage.ts`

Measures how much CPU, memory and processes one agent launch uses, and marks the agent as running meanwhile.

The readings go into the factory's recorded run facts, from which its statistics are made, and the marker file lets the machine sampler count running agents. The process that runs an agent measures it from what the engine tells of the thread's processes.

Consumes:
- The engine's `resourceUsage` of a thread, which answers null once the thread's process ended
- The agent's Pi-shaped events: the first `turn_start` dates the first model request
- A run-fact writer that does not reject: readings are written one after another, and a rejected write would skip the later ones

Provides:
- Readings that each hold the use since the launch began and the time from the launch to the first model request
- An end that can be called repeatedly: the last reading and the marker's removal happen once, and it resolves when the readings are written
- A marker file per session, holding the pid of the measuring process

Invariants:
- A thread is followed before a turn is sent to it, so what its process used earlier is not counted
- A later reading of a thread never drops a figure an earlier one had
- A marker is removed only while it still holds this process's pid: a later launch of the same session may have replaced it

State:
- Markers lie in `<factory home>/run-facts/machine/running/<session>`; baselines and latest figures live in memory

Facts:
- A thread is also read after each model response, since the figures of an ended process are gone
- A thread's process started before the launch gives a memory or process peak only when the peak rose during it, else null
- Several processes of one thread within a launch add their CPU time and take the highest peak; a figure one of them lacks is null
- A thread launch tells no stalled CPU time
- The marker is renamed into place because a half-written one would look like that of a dead process

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](../base/control-group.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`measureThreadAgent`](#interface-measureThreadAgent) | function | ×2 | ×2 | Measures the launch of `session` as a thread of `engine`, from now on. | `packages/agent-factory/src/pool/agent-usage.ts:125-154` |
| [`ThreadMeasurement`](#interface-ThreadMeasurement) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/agent-usage.ts:19-28` |
| [`runningMarker`](#interface-runningMarker) | constant | ×0 | ×0 | Holds the pid of the process that measures the launch of `session`, while it does. | `packages/agent-factory/src/pool/agent-usage.ts:34` |

<a id="interface-measureThreadAgent"></a>

**`measureThreadAgent`** · `packages/agent-factory/src/pool/agent-usage.ts:125-154` · function · ×2 files · ×2 uses

```ts
export function measureThreadAgent(session: string, engine: Pick<Engine, "resourceUsage">): ThreadMeasurement
```

Measures the launch of `session` as a thread of `engine`, from now on.

<a id="interface-ThreadMeasurement"></a>

**`ThreadMeasurement`** · `packages/agent-factory/src/pool/agent-usage.ts:19-28` · interface · ×1 files · ×1 uses

```ts
export interface ThreadMeasurement
```

<a id="interface-runningMarker"></a>

**`runningMarker`** · `packages/agent-factory/src/pool/agent-usage.ts:34` · constant · ×0 files · ×0 uses

```ts
export const runningMarker
```

Holds the pid of the process that measures the launch of `session`, while it does.
