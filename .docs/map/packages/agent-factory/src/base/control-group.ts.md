# `packages/agent-factory/src/base/control-group.ts`

Reads from Linux control groups how much CPU and memory the factory's processes use, and names those groups

The factory sorts its processes into systemd slices, named control groups for agents, heavy commands and browsers. This file holds these names for the factory's code and reads the kernel's figures for them, for command measurement, agent measurement and the machine sampler; genai-host, which imports no factory code, repeats the name of the browser slice.

Consumes:
- cgroup v2 under `/sys/fs/cgroup` and the pressure files under `/proc`
- The systemd user manager's socket, to tell whether scopes can be started

Provides:
- Usage of a group, usage between two readings, and its memory peak from a chosen moment on
- CPU and memory pressure of a group or the whole machine
- The names of the factory's slices and where their groups lie
- Where the user manager's socket lies, also for a process with `XDG_RUNTIME_DIR` unset or empty: then `/run/user/<uid>`

Invariants:
- A missing, unreadable or malformed file never throws: that figure alone is null
- Has no runtime import outside node built-ins, because the process starter and through it every task runner import it
- Slice names nest by their dashes: renaming one moves it in the systemd tree

Facts:
- A group is gone as soon as its last process ended: read a command's figures before that
- A missing factory slice means that nothing runs in it only when the user manager is reachable, since systemd removes empty slices
- A non-empty `XDG_RUNTIME_DIR` wins, also one that holds no manager: then the manager counts as unreachable
- A peak between two readings is null unless it rose in between, so it is never an overestimate
- Resetting the memory peak needs kernel 6.12; on older ones the tracked peak is null
- The end of a memory peak tracker must be called: it closes the open file
- Memory figures include the page cache

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENTS_SLICE`](#interface-AGENTS_SLICE) | constant | ×3 | ×4 | Holds every runner `spawn.ts` starts, with the agents in them. | `packages/agent-factory/src/base/control-group.ts:16` |
| [`STANDING_SLICE`](#interface-STANDING_SLICE) | constant | ×3 | ×3 | Lies inside the agents' slice and holds its standing runners, which stay up without work of their own. | `packages/agent-factory/src/base/control-group.ts:18` |
| [`sliceControlGroup`](#interface-sliceControlGroup) | function | ×3 | ×6 | The group of a factory slice of this user; a unit in it is the subdirectory of the unit's name. | `packages/agent-factory/src/base/control-group.ts:66-70` |
| [`HEAVY_SLICE`](#interface-HEAVY_SLICE) | constant | ×2 | ×5 | Holds one unit per measured command that runs now, nothing else. | `packages/agent-factory/src/base/control-group.ts:20` |
| [`isUserManagerReachable`](#interface-isUserManagerReachable) | function | ×2 | ×2 | Whether a systemd user manager accepts connections of this process; says nothing about `systemd-run` on PATH. | `packages/agent-factory/src/base/control-group.ts:209-218` |
| [`readCpuWeight`](#interface-readCpuWeight) | function | ×2 | ×2 | The group's share of a busy CPU next to its siblings (default 100). | `packages/agent-factory/src/base/control-group.ts:73-75` |
| [`readGroupUsage`](#interface-readGroupUsage) | function | ×2 | ×3 | What the group used since it began, everything that ever ran in it included. | `packages/agent-factory/src/base/control-group.ts:78-87` |
| [`unitsInGroup`](#interface-unitsInGroup) | function | ×2 | ×3 | The names of the units directly inside a group, null when it does not exist. systemd removes an empty slice: with the… | `packages/agent-factory/src/base/control-group.ts:182-189` |
| [`BROWSER_SLICE`](#interface-BROWSER_SLICE) | constant | ×1 | ×3 | Holds the scope of every agent-browser command that may start a browser; the browser lives on in it (`spawn.ts`). | `packages/agent-factory/src/base/control-group.ts:22` |
| [`FACTORY_SLICE`](#interface-FACTORY_SLICE) | constant | ×1 | ×2 | Holds all of the above, as systemd nests a slice by the dashes of its name: its CPU weight is the whole factory's. | `packages/agent-factory/src/base/control-group.ts:24` |
| [`StalledTime`](#interface-StalledTime) | type | ×1 | ×1 | Time since the group (or the machine) began in which at least one process waited for a core, or for memory. | `packages/agent-factory/src/base/control-group.ts:31` |
| [`countProcesses`](#interface-countProcesses) | function | ×1 | ×1 | How many processes run directly in the group, zombies not counted; null when it does not exist. | `packages/agent-factory/src/base/control-group.ts:192-198` |
| [`ownControlGroup`](#interface-ownControlGroup) | function | ×1 | ×1 | The group of the calling process, null without cgroup v2. | `packages/agent-factory/src/base/control-group.ts:56-63` |
| [`readGroupStalled`](#interface-readGroupStalled) | function | ×1 | ×2 |  | `packages/agent-factory/src/base/control-group.ts:151-156` |
| [`readMachineStalled`](#interface-readMachineStalled) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/control-group.ts:158-163` |
| [`readMemoryAvailableBytes`](#interface-readMemoryAvailableBytes) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/control-group.ts:173-176` |
| [`stalledShare`](#interface-stalledShare) | function | ×1 | ×1 | The share (0..1) of an interval that was stalled, from the stalled time at its two ends. | `packages/agent-factory/src/base/control-group.ts:166-171` |
| [`trackMemoryPeak`](#interface-trackMemoryPeak) | function | ×1 | ×2 | Follows the group's memory peak from now on; `end` answers it in bytes, once, and must be called. A write to… | `packages/agent-factory/src/base/control-group.ts:121-149` |
| [`usageBetween`](#interface-usageBetween) | function | ×1 | ×1 | What one group used between two readings of it. | `packages/agent-factory/src/base/control-group.ts:106-114` |
| [`userRuntimeDirectory`](#interface-userRuntimeDirectory) | function | ×1 | ×2 | Where the user manager's socket lies: the `XDG_RUNTIME_DIR` of `env`, else systemd's standard place, as for a command… | `packages/agent-factory/src/base/control-group.ts:204-206` |

<a id="interface-AGENTS_SLICE"></a>

**`AGENTS_SLICE`** · `packages/agent-factory/src/base/control-group.ts:16` · constant · ×3 files · ×4 uses

```ts
export const AGENTS_SLICE
```

Holds every runner `spawn.ts` starts, with the agents in them.

<a id="interface-STANDING_SLICE"></a>

**`STANDING_SLICE`** · `packages/agent-factory/src/base/control-group.ts:18` · constant · ×3 files · ×3 uses

```ts
export const STANDING_SLICE
```

Lies inside the agents' slice and holds its standing runners, which stay up without work of their own.

<a id="interface-sliceControlGroup"></a>

**`sliceControlGroup`** · `packages/agent-factory/src/base/control-group.ts:66-70` · function · ×3 files · ×6 uses

```ts
export function sliceControlGroup(slice: typeof FACTORY_SLICE | typeof AGENTS_SLICE | typeof HEAVY_SLICE | typeof BROWSER_SLICE): string
```

The group of a factory slice of this user; a unit in it is the subdirectory of the unit's name.

<a id="interface-HEAVY_SLICE"></a>

**`HEAVY_SLICE`** · `packages/agent-factory/src/base/control-group.ts:20` · constant · ×2 files · ×5 uses

```ts
export const HEAVY_SLICE
```

Holds one unit per measured command that runs now, nothing else.

<a id="interface-isUserManagerReachable"></a>

**`isUserManagerReachable`** · `packages/agent-factory/src/base/control-group.ts:209-218` · function · ×2 files · ×2 uses

```ts
export function isUserManagerReachable(runtimeDirectory = userRuntimeDirectory()): Promise<boolean>
```

Whether a systemd user manager accepts connections of this process; says nothing about `systemd-run` on PATH.

<a id="interface-readCpuWeight"></a>

**`readCpuWeight`** · `packages/agent-factory/src/base/control-group.ts:73-75` · function · ×2 files · ×2 uses

```ts
export function readCpuWeight(group: string): number | null
```

The group's share of a busy CPU next to its siblings (default 100).

<a id="interface-readGroupUsage"></a>

**`readGroupUsage`** · `packages/agent-factory/src/base/control-group.ts:78-87` · function · ×2 files · ×3 uses

```ts
export function readGroupUsage(group: string): MachineUsage
```

What the group used since it began, everything that ever ran in it included.

<a id="interface-unitsInGroup"></a>

**`unitsInGroup`** · `packages/agent-factory/src/base/control-group.ts:182-189` · function · ×2 files · ×3 uses

```ts
export function unitsInGroup(group: string): string[] | null
```

The names of the units directly inside a group, null when it does not exist.
systemd removes an empty slice: with the user manager reachable, null for a factory slice means nothing runs in it.

<a id="interface-BROWSER_SLICE"></a>

**`BROWSER_SLICE`** · `packages/agent-factory/src/base/control-group.ts:22` · constant · ×1 files · ×3 uses

```ts
export const BROWSER_SLICE
```

Holds the scope of every agent-browser command that may start a browser; the browser lives on in it (`spawn.ts`).

<a id="interface-FACTORY_SLICE"></a>

**`FACTORY_SLICE`** · `packages/agent-factory/src/base/control-group.ts:24` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_SLICE
```

Holds all of the above, as systemd nests a slice by the dashes of its name: its CPU weight is the whole factory's.

<a id="interface-StalledTime"></a>

**`StalledTime`** · `packages/agent-factory/src/base/control-group.ts:31` · type · ×1 files · ×1 uses

```ts
export type StalledTime
```

Time since the group (or the machine) began in which at least one process waited for a core, or for memory.

<a id="interface-countProcesses"></a>

**`countProcesses`** · `packages/agent-factory/src/base/control-group.ts:192-198` · function · ×1 files · ×1 uses

```ts
export function countProcesses(group: string): number | null
```

How many processes run directly in the group, zombies not counted; null when it does not exist.

<a id="interface-ownControlGroup"></a>

**`ownControlGroup`** · `packages/agent-factory/src/base/control-group.ts:56-63` · function · ×1 files · ×1 uses

```ts
export function ownControlGroup(processGroupFile = "/proc/self/cgroup"): string | null
```

The group of the calling process, null without cgroup v2.

<a id="interface-readGroupStalled"></a>

**`readGroupStalled`** · `packages/agent-factory/src/base/control-group.ts:151-156` · function · ×1 files · ×2 uses

```ts
export function readGroupStalled(group: string): StalledTime
```

<a id="interface-readMachineStalled"></a>

**`readMachineStalled`** · `packages/agent-factory/src/base/control-group.ts:158-163` · function · ×1 files · ×1 uses

```ts
export function readMachineStalled(procDirectory = "/proc"): StalledTime
```

<a id="interface-readMemoryAvailableBytes"></a>

**`readMemoryAvailableBytes`** · `packages/agent-factory/src/base/control-group.ts:173-176` · function · ×1 files · ×1 uses

```ts
export function readMemoryAvailableBytes(procDirectory = "/proc"): number | null
```

<a id="interface-stalledShare"></a>

**`stalledShare`** · `packages/agent-factory/src/base/control-group.ts:166-171` · function · ×1 files · ×1 uses

```ts
export function stalledShare(firstStalledMs: number | null, lastStalledMs: number | null, intervalMs: number): number | null
```

The share (0..1) of an interval that was stalled, from the stalled time at its two ends.

<a id="interface-trackMemoryPeak"></a>

**`trackMemoryPeak`** · `packages/agent-factory/src/base/control-group.ts:121-149` · function · ×1 files · ×2 uses

```ts
export function trackMemoryPeak(group: string): { end(): number | null }
```

Follows the group's memory peak from now on; `end` answers it in bytes, once, and must be called.
A write to `memory.peak` (kernel 6.12 on) resets the peak for reads through the same open file only, so trackers and
`readGroupUsage` do not disturb each other.

<a id="interface-usageBetween"></a>

**`usageBetween`** · `packages/agent-factory/src/base/control-group.ts:106-114` · function · ×1 files · ×1 uses

```ts
export function usageBetween(first: MachineUsage, last: MachineUsage): MachineUsage
```

What one group used between two readings of it.
- A peak is known only when the group's peak rose in between, else null: never an overestimate
- `trackMemoryPeak` answers the memory peak also when it did not rise; the kernel has no such reset for processes

<a id="interface-userRuntimeDirectory"></a>

**`userRuntimeDirectory`** · `packages/agent-factory/src/base/control-group.ts:204-206` · function · ×1 files · ×2 uses

```ts
export function userRuntimeDirectory(env: Record<string, string | undefined> = process.env): string
```

Where the user manager's socket lies: the `XDG_RUNTIME_DIR` of `env`, else systemd's standard place, as for a command
started with a bare environment. An empty value counts as unset, as the XDG specification has it.
