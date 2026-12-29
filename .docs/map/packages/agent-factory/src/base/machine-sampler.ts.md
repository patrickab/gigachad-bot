# `packages/agent-factory/src/base/machine-sampler.ts`

Defines what a sample of the machine's load holds and starts the one background process that takes them

The factory runs many agents and heavy commands on one machine; samples show how much of the time work had to wait for CPU or memory. Starting a factory runner that holds a lock also starts the sampler unless one runs, so nobody has to think of it; the runner that brings worktrees up to a moved branch holds none and does not start it.

Consumes:
- Control group and pressure figures, null where they cannot be read
- Marker files, one per measured agent launch, each with the pid of the process that measures it

Provides:
- A reading of the machine now, and the sample two successive readings make
- The start of the sampler, which never throws: a failure goes to its log and the next runner tries again

Invariants:
- One sampler per factory home, held by a lock
- Standing processes such as the sampler and the tool server never count as work, else the sampler would run forever
- `lock.ts` and this file import each other: nothing of either may run while the modules load

State:
- `<factory home>/run-facts/machine/`: the sampler's lock and log, and the markers of running agents

Facts:
- `FACTORY_MACHINE_SAMPLER=off` keeps a sampler from starting; tests set it so that none outlives them
- By default it samples every 10 s and ends after 5 minutes without factory work
- Starting the sampler calls itself again through the runner start; the lock held by then ends that second call
- The first sample has no stalled shares, as a share needs two readings
- The heavy commands' figures are null without a systemd user manager, not zero

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-sampler-runner.ts`](machine-sampler-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachineReading`](#interface-MachineReading) | type | ×1 | ×1 | The machine at one moment; stalled and CPU times are totals that only grow. | `packages/agent-factory/src/base/machine-sampler.ts:45-58` |
| [`SamplerWatch`](#interface-SamplerWatch) | type | ×1 | ×1 | What a sampler watches and how often; a test watches folders of its own. | `packages/agent-factory/src/base/machine-sampler.ts:42` |
| [`readMachine`](#interface-readMachine) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-sampler.ts:76-91` |
| [`sampleOf`](#interface-sampleOf) | function | ×1 | ×1 | The sample of `reading`, its shares over the time since `previous`; the first sample's CPU time is that of the… | `packages/agent-factory/src/base/machine-sampler.ts:94-107` |
| [`samplerLock`](#interface-samplerLock) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-sampler.ts:60` |
| [`startMachineSampler`](#interface-startMachineSampler) | function | ×1 | ×1 | Starts the sampler unless one runs. Never throws: a failed start goes to `sampler.log` and the next runner tries again.… | `packages/agent-factory/src/base/machine-sampler.ts:122-134` |
| [`SAMPLER_ENV`](#interface-SAMPLER_ENV) | constant | ×0 | ×0 | Set to `off`, no sampler starts: a test's runners must not leave one behind (`test-preload.ts`). | `packages/agent-factory/src/base/machine-sampler.ts:39` |

<a id="interface-MachineReading"></a>

**`MachineReading`** · `packages/agent-factory/src/base/machine-sampler.ts:45-58` · type · ×1 files · ×1 uses

```ts
export type MachineReading
```

The machine at one moment; stalled and CPU times are totals that only grow.

<a id="interface-SamplerWatch"></a>

**`SamplerWatch`** · `packages/agent-factory/src/base/machine-sampler.ts:42` · type · ×1 files · ×1 uses

```ts
export type SamplerWatch
```

What a sampler watches and how often; a test watches folders of its own.

<a id="interface-readMachine"></a>

**`readMachine`** · `packages/agent-factory/src/base/machine-sampler.ts:76-91` · function · ×1 files · ×1 uses

```ts
export async function readMachine({ heavyGroup, agentsGroup }: SamplerWatch): Promise<MachineReading>
```

<a id="interface-sampleOf"></a>

**`sampleOf`** · `packages/agent-factory/src/base/machine-sampler.ts:94-107` · function · ×1 files · ×1 uses

```ts
export function sampleOf(previous: MachineReading | null, reading: MachineReading): Omit<MachineSample, "machine">
```

The sample of `reading`, its shares over the time since `previous`; the first sample's CPU time is that of the sampler's start.

<a id="interface-samplerLock"></a>

**`samplerLock`** · `packages/agent-factory/src/base/machine-sampler.ts:60` · constant · ×1 files · ×1 uses

```ts
export const samplerLock
```

<a id="interface-startMachineSampler"></a>

**`startMachineSampler`** · `packages/agent-factory/src/base/machine-sampler.ts:122-134` · function · ×1 files · ×1 uses

```ts
export async function startMachineSampler(watch: SamplerWatch = factoryWatch()): Promise<void>
```

Starts the sampler unless one runs. Never throws: a failed start goes to `sampler.log` and the next runner tries again.
`startRunner` calls this for the sampler too; the lock, held by then, ends that second call.

<a id="interface-SAMPLER_ENV"></a>

**`SAMPLER_ENV`** · `packages/agent-factory/src/base/machine-sampler.ts:39` · constant · ×0 files · ×0 uses

```ts
export const SAMPLER_ENV
```

Set to `off`, no sampler starts: a test's runners must not leave one behind (`test-preload.ts`).
