# `packages/agent-factory/src/base/control-group.ts`

Reads from Linux control groups how much CPU and memory the factory's processes use, and names those groups

The factory sorts its processes into systemd slices, named control groups for agents, heavy commands and browsers. This file holds the names of the factory's own slices and reads the kernel's figures, for command measurement, agent measurement and the machine sampler. The browser slice, which genai-host uses too, is named in the machine-settings package.

Consumes:
- cgroup v2 under `/sys/fs/cgroup` and the pressure files under `/proc`
- The systemd user manager's socket, to tell whether scopes can be started
- The type of the browser slice's name from machine-settings, so that its group can be asked for like the factory's own

Provides:
- Usage of a group and the usage between two readings
- CPU and memory pressure of a group or the whole machine
- The names of the factory's own slices and where the groups of these and of the browser slice lie
- Where the user manager's socket lies, also for a process with `XDG_RUNTIME_DIR` unset or empty: then `/run/user/<uid>`

Invariants:
- A missing, unreadable or malformed file never throws: that figure alone is null
- Has no runtime import outside node built-ins (the machine-settings import is a type only), because the process starter and through it every task runner import it
- Slice names nest by their dashes: renaming one moves it in the systemd tree

Facts:
- A group is gone as soon as its last process ended: read a command's figures before that
- A missing factory slice means that nothing runs in it only when the user manager is reachable, since systemd removes empty slices
- A non-empty `XDG_RUNTIME_DIR` wins, also one that holds no manager: then the manager counts as unreachable
- A peak between two readings is null unless it rose in between, so it is never an overestimate
- Memory figures include the page cache

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](base-test-kit.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/base/read-only-view.ts`](read-only-view.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENTS_SLICE`](#interface-AGENTS_SLICE) | constant | ×4 | ×5 | Holds every runner `spawn.ts` starts, with the agents in them. | `packages/agent-factory/src/base/control-group.ts:17` |
| [`STANDING_SLICE`](#interface-STANDING_SLICE) | constant | ×3 | ×3 | Lies inside the agents' slice and holds its standing runners, which stay up without work of their own. | `packages/agent-factory/src/base/control-group.ts:19` |
| [`isUserManagerReachable`](#interface-isUserManagerReachable) | function | ×3 | ×3 | Whether a systemd user manager accepts connections of this process; says nothing about `systemd-run` on PATH. | `packages/agent-factory/src/base/control-group.ts:172-181` |
| [`sliceControlGroup`](#interface-sliceControlGroup) | function | ×3 | ×6 | The group of a factory slice of this user; a unit in it is the subdirectory of the unit's name. | `packages/agent-factory/src/base/control-group.ts:65-69` |
| [`HEAVY_SLICE`](#interface-HEAVY_SLICE) | constant | ×2 | ×5 | Holds one unit per measured command that runs now, nothing else. | `packages/agent-factory/src/base/control-group.ts:21` |
| [`readCpuWeight`](#interface-readCpuWeight) | function | ×2 | ×2 | The group's share of a busy CPU next to its siblings (default 100). | `packages/agent-factory/src/base/control-group.ts:72-74` |
| [`unitsInGroup`](#interface-unitsInGroup) | function | ×2 | ×3 | The names of the units directly inside a group, null when it does not exist. systemd removes an empty slice: with the… | `packages/agent-factory/src/base/control-group.ts:145-152` |
| [`userRuntimeDirectory`](#interface-userRuntimeDirectory) | function | ×2 | ×3 | Where the user manager's socket lies: the `XDG_RUNTIME_DIR` of `env`, else systemd's standard place, as for a command… | `packages/agent-factory/src/base/control-group.ts:167-169` |
| [`FACTORY_SLICE`](#interface-FACTORY_SLICE) | constant | ×1 | ×2 | Holds all of the above, as systemd nests a slice by the dashes of its name: its CPU weight is the whole factory's. | `packages/agent-factory/src/base/control-group.ts:23` |
| [`StalledTime`](#interface-StalledTime) | type | ×1 | ×1 | Time since the group (or the machine) began in which at least one process waited for a core, or for memory. | `packages/agent-factory/src/base/control-group.ts:30` |
| [`countProcesses`](#interface-countProcesses) | function | ×1 | ×1 | How many processes run directly in the group, zombies not counted; null when it does not exist. | `packages/agent-factory/src/base/control-group.ts:155-161` |
| [`readGroupStalled`](#interface-readGroupStalled) | function | ×1 | ×2 |  | `packages/agent-factory/src/base/control-group.ts:114-119` |
| [`readGroupUsage`](#interface-readGroupUsage) | function | ×1 | ×1 | What the group used since it began, everything that ever ran in it included. | `packages/agent-factory/src/base/control-group.ts:77-86` |
| [`readMachineStalled`](#interface-readMachineStalled) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/control-group.ts:121-126` |
| [`readMemoryAvailableBytes`](#interface-readMemoryAvailableBytes) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/control-group.ts:136-139` |
| [`stalledShare`](#interface-stalledShare) | function | ×1 | ×1 | The share (0..1) of an interval that was stalled, from the stalled time at its two ends. | `packages/agent-factory/src/base/control-group.ts:129-134` |
| [`usageBetween`](#interface-usageBetween) | function | ×1 | ×1 | What one group used between two readings of it. | `packages/agent-factory/src/base/control-group.ts:104-112` |
| [`ownControlGroup`](#interface-ownControlGroup) | function | ×0 | ×0 | The group of the calling process, null without cgroup v2. | `packages/agent-factory/src/base/control-group.ts:55-62` |

<a id="interface-AGENTS_SLICE"></a>

**`AGENTS_SLICE`** · `packages/agent-factory/src/base/control-group.ts:17` · constant · ×4 files · ×5 uses

```ts
export const AGENTS_SLICE
```

Holds every runner `spawn.ts` starts, with the agents in them.

<a id="interface-STANDING_SLICE"></a>

**`STANDING_SLICE`** · `packages/agent-factory/src/base/control-group.ts:19` · constant · ×3 files · ×3 uses

```ts
export const STANDING_SLICE
```

Lies inside the agents' slice and holds its standing runners, which stay up without work of their own.

<a id="interface-isUserManagerReachable"></a>

**`isUserManagerReachable`** · `packages/agent-factory/src/base/control-group.ts:172-181` · function · ×3 files · ×3 uses

```ts
export function isUserManagerReachable(runtimeDirectory = userRuntimeDirectory()): Promise<boolean>
```

Whether a systemd user manager accepts connections of this process; says nothing about `systemd-run` on PATH.

<a id="interface-sliceControlGroup"></a>

**`sliceControlGroup`** · `packages/agent-factory/src/base/control-group.ts:65-69` · function · ×3 files · ×6 uses

```ts
export function sliceControlGroup(slice: typeof FACTORY_SLICE | typeof AGENTS_SLICE | typeof HEAVY_SLICE | typeof BROWSER_SLICE): string
```

The group of a factory slice of this user; a unit in it is the subdirectory of the unit's name.

<a id="interface-HEAVY_SLICE"></a>

**`HEAVY_SLICE`** · `packages/agent-factory/src/base/control-group.ts:21` · constant · ×2 files · ×5 uses

```ts
export const HEAVY_SLICE
```

Holds one unit per measured command that runs now, nothing else.

<a id="interface-readCpuWeight"></a>

**`readCpuWeight`** · `packages/agent-factory/src/base/control-group.ts:72-74` · function · ×2 files · ×2 uses

```ts
export function readCpuWeight(group: string): number | null
```

The group's share of a busy CPU next to its siblings (default 100).

<a id="interface-unitsInGroup"></a>

**`unitsInGroup`** · `packages/agent-factory/src/base/control-group.ts:145-152` · function · ×2 files · ×3 uses

```ts
export function unitsInGroup(group: string): string[] | null
```

The names of the units directly inside a group, null when it does not exist.
systemd removes an empty slice: with the user manager reachable, null for a factory slice means nothing runs in it.

<a id="interface-userRuntimeDirectory"></a>

**`userRuntimeDirectory`** · `packages/agent-factory/src/base/control-group.ts:167-169` · function · ×2 files · ×3 uses

```ts
export function userRuntimeDirectory(env: Record<string, string | undefined> = process.env): string
```

Where the user manager's socket lies: the `XDG_RUNTIME_DIR` of `env`, else systemd's standard place, as for a command
started with a bare environment. An empty value counts as unset, as the XDG specification has it.

<a id="interface-FACTORY_SLICE"></a>

**`FACTORY_SLICE`** · `packages/agent-factory/src/base/control-group.ts:23` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_SLICE
```

Holds all of the above, as systemd nests a slice by the dashes of its name: its CPU weight is the whole factory's.

<a id="interface-StalledTime"></a>

**`StalledTime`** · `packages/agent-factory/src/base/control-group.ts:30` · type · ×1 files · ×1 uses

```ts
export type StalledTime
```

Time since the group (or the machine) began in which at least one process waited for a core, or for memory.

<a id="interface-countProcesses"></a>

**`countProcesses`** · `packages/agent-factory/src/base/control-group.ts:155-161` · function · ×1 files · ×1 uses

```ts
export function countProcesses(group: string): number | null
```

How many processes run directly in the group, zombies not counted; null when it does not exist.

<a id="interface-readGroupStalled"></a>

**`readGroupStalled`** · `packages/agent-factory/src/base/control-group.ts:114-119` · function · ×1 files · ×2 uses

```ts
export function readGroupStalled(group: string): StalledTime
```

<a id="interface-readGroupUsage"></a>

**`readGroupUsage`** · `packages/agent-factory/src/base/control-group.ts:77-86` · function · ×1 files · ×1 uses

```ts
export function readGroupUsage(group: string): MachineUsage
```

What the group used since it began, everything that ever ran in it included.

<a id="interface-readMachineStalled"></a>

**`readMachineStalled`** · `packages/agent-factory/src/base/control-group.ts:121-126` · function · ×1 files · ×1 uses

```ts
export function readMachineStalled(procDirectory = "/proc"): StalledTime
```

<a id="interface-readMemoryAvailableBytes"></a>

**`readMemoryAvailableBytes`** · `packages/agent-factory/src/base/control-group.ts:136-139` · function · ×1 files · ×1 uses

```ts
export function readMemoryAvailableBytes(procDirectory = "/proc"): number | null
```

<a id="interface-stalledShare"></a>

**`stalledShare`** · `packages/agent-factory/src/base/control-group.ts:129-134` · function · ×1 files · ×1 uses

```ts
export function stalledShare(firstStalledMs: number | null, lastStalledMs: number | null, intervalMs: number): number | null
```

The share (0..1) of an interval that was stalled, from the stalled time at its two ends.

<a id="interface-usageBetween"></a>

**`usageBetween`** · `packages/agent-factory/src/base/control-group.ts:104-112` · function · ×1 files · ×1 uses

```ts
export function usageBetween(first: MachineUsage, last: MachineUsage): MachineUsage
```

What one group used between two readings of it.
- A peak is known only when the group's peak rose in between, else null: never an overestimate

<a id="interface-ownControlGroup"></a>

**`ownControlGroup`** · `packages/agent-factory/src/base/control-group.ts:55-62` · function · ×0 files · ×0 uses

```ts
export function ownControlGroup(processGroupFile = "/proc/self/cgroup"): string | null
```

The group of the calling process, null without cgroup v2.
