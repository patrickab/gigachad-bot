# `packages/agent-factory/src/pool/agent-usage.ts`

Measures how much CPU, memory and processes one agent run uses, and marks the agent as running meanwhile.

The process that hosts an agent measures itself through its control group, the Linux kernel's accounting unit for a set of processes. The readings go into the factory's recorded run facts, from which its statistics are made. The marker file lets the machine sampler count the agents that run in such a host process; an agent that runs as a thread of the Pi engine has none.

Consumes:
- The control group of the hosting process, told apart by the scope name `run-p<pid>-...` that `systemd-run --scope` gives it
- A run-fact writer that does not reject: readings are written one after another, and a rejected write would skip the later ones

Provides:
- Readings that each hold the use since the launch began, not since the reading before
- An end that can be called repeatedly: the last reading and the marker's removal happen once, and it resolves when the readings are written
- A marker file per session, holding the pid of the measuring process

Invariants:
- The next memory peak tracker starts before the current one ends, so no peak falls between two readings
- A marker is removed only while it still holds this process's pid: a later launch of the same session may have replaced it

State:
- Markers lie in `<factory home>/run-facts/machine/running/<session>`; the first reading and the highest memory peak live in memory

Facts:
- Without a scope of its own the runner shares its caller's group: the readings are still written, with every figure null
- The control group outlives a launch, so the figures are differences from the launch's start
- The marker is renamed into place because a half-written one would look like that of a dead process
- When one interval's memory peak cannot be read, all later readings of the launch use the group's plain usage figure instead of the tracked peak
- A failure to place the marker is only logged

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](../base/control-group.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](pi-slot-host-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentMeasurement`](#interface-AgentMeasurement) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/agent-usage.ts:15-20` |
| [`measureAgent`](#interface-measureAgent) | function | ×1 | ×1 | Measures the launch of `session` from now on, in `group` (null: its processes cannot be told apart from others). | `packages/agent-factory/src/pool/agent-usage.ts:86-107` |
| [`ownRunnerGroup`](#interface-ownRunnerGroup) | function | ×0 | ×0 | `group` when it is the runner `pid`'s own, in whatever slice; null when the runner started without a scope and so… | `packages/agent-factory/src/pool/agent-usage.ts:32-35` |
| [`runningMarker`](#interface-runningMarker) | constant | ×0 | ×0 | Holds the pid of the process that measures the launch of `session`, while it does. | `packages/agent-factory/src/pool/agent-usage.ts:26` |

<a id="interface-AgentMeasurement"></a>

**`AgentMeasurement`** · `packages/agent-factory/src/pool/agent-usage.ts:15-20` · interface · ×1 files · ×1 uses

```ts
export interface AgentMeasurement
```

<a id="interface-measureAgent"></a>

**`measureAgent`** · `packages/agent-factory/src/pool/agent-usage.ts:86-107` · function · ×1 files · ×1 uses

```ts
export function measureAgent(session: string, group: string | null = ownRunnerGroup()): AgentMeasurement
```

Measures the launch of `session` from now on, in `group` (null: its processes cannot be told apart from others).

<a id="interface-ownRunnerGroup"></a>

**`ownRunnerGroup`** · `packages/agent-factory/src/pool/agent-usage.ts:32-35` · function · ×0 files · ×0 uses

```ts
export function ownRunnerGroup(group = ownControlGroup(), pid = process.pid): string | null
```

`group` when it is the runner `pid`'s own, in whatever slice; null when the runner started without a scope and so
shares its caller's. `systemd-run --scope` names the scope after its pid (`run-p<pid>-i<id>.scope`), then execs the runner.

<a id="interface-runningMarker"></a>

**`runningMarker`** · `packages/agent-factory/src/pool/agent-usage.ts:26` · constant · ×0 files · ×0 uses

```ts
export const runningMarker
```

Holds the pid of the process that measures the launch of `session`, while it does.
