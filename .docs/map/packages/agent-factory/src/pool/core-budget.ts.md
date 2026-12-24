# `packages/agent-factory/src/pool/core-budget.ts`

Shares the machine's processor cores among heavy commands: each waits its turn, then runs on the cores it booked.

Many agents and merges run tests on one machine at once; without a common budget they would slow each other down. There is no central scheduler: every waiting process looks at the shared bookings itself and starts once the common rule allows it. Test runs, gates (the checks before a merge) and the measured commands of agents pass through here.

Consumes:
- `<factory home>/machine.yaml` for the cores, the reserved cores, the size of a suite and how many suites run at once; read at every look
- Recorded sizes for checks and probes; suites and measurements take the configured suite size
- The number of live browsers, counted as units of the browser control group
- The measured runner, which records the wait and enforces the cores through a systemd user scope; where none can be started, the command runs without a limit

Provides:
- A command run on its booked cores, with the core count in `FACTORY_TEST_JOBS`
- The same for a command line on the caller's own streams, answering its exit code or 128 plus the signal
- A pure decision on which waiters may start
- A look at who holds cores, who waits and what browsers take

Invariants:
- A booking gets its cores only under `budget.lock`, after the decision was made again there
- All processes order the waiters alike (by id, then by turn), else two of the same age could each wait for the other
- A command inside a booked one books nothing: waiting for cores its parent holds could deadlock
- A measurement never runs beside another booked command
- Browsers never take so many cores that one suite could not start

State:
- `<factory home>/core-budget/bookings/` holds one file per booking, waiting while its `gotAt` is null

Facts:
- Turns: checks first, then merges, then agents, the oldest first within each; a waiter that cannot start lets the next ones pass
- After 10 minutes of waiting, nothing younger may start where that would delay the waiter
- A nested command (`FACTORY_SLOT_HELD` set) runs at once, without a limit of its own, and its usage figures are all null
- An invalid `machine.yaml` makes waiting and new commands fail, not fall back to the defaults
- Defaults: all hardware threads, 4 reserved, 8 per suite, 2 suites
- A request larger than the bookable cores is cut to them, so it does not wait forever
- A booking belongs to a pid and its start time; whoever reads the bookings removes those of dead processes
- A booking that starts at its first look is never seen as waiting: a waiter writes its file only after a look failed
- A browser that starts later takes no cores back from running commands; it only shrinks what new ones can book

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](../base/control-group.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](../base/machine-usage.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](core-sizes.ts.md)

## Imported by

- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](borrowed-folder.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CoreRequest`](#interface-CoreRequest) | type | ×2 | ×2 | A browser is never booked. | `packages/agent-factory/src/pool/core-budget.ts:48` |
| [`isWaitingForCores`](#interface-isWaitingForCores) | function | ×2 | ×2 | Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now. | `packages/agent-factory/src/pool/core-budget.ts:327-331` |
| [`runBookedAttached`](#interface-runBookedAttached) | function | ×2 | ×2 | `runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's… | `packages/agent-factory/src/pool/core-budget.ts:284-309` |
| [`runBooked`](#interface-runBooked) | function | ×1 | ×1 | Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command. | `packages/agent-factory/src/pool/core-budget.ts:260-281` |
| [`BookedOptions`](#interface-BookedOptions) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:61-68` |
| [`CoreClaim`](#interface-CoreClaim) | type | ×0 | ×0 | What the decision sees of a booking: the cores it holds, or wants while it waits. | `packages/agent-factory/src/pool/core-budget.ts:71` |
| [`CoresLook`](#interface-CoresLook) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:52-59` |
| [`MachineBudget`](#interface-MachineBudget) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:50` |
| [`OVERTAKING_LIMIT_MS`](#interface-OVERTAKING_LIMIT_MS) | constant | ×0 | ×0 | How long a waiter may be overtaken: from then on nothing younger starts where that would delay it. | `packages/agent-factory/src/pool/core-budget.ts:38` |
| [`SLOT_HELD_ENV`](#interface-SLOT_HELD_ENV) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:35` |
| [`TEST_JOBS_ENV`](#interface-TEST_JOBS_ENV) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:34` |
| [`claimsToStart`](#interface-claimsToStart) | function | ×0 | ×0 | The waiting claims that may start now, each with the cores it gets. | `packages/agent-factory/src/pool/core-budget.ts:139-160` |
| [`lookCores`](#interface-lookCores) | function | ×0 | ×0 | Who holds cores, who waits for them and which browsers live now. | `packages/agent-factory/src/pool/core-budget.ts:312-324` |
| [`readMachineBudget`](#interface-readMachineBudget) | function | ×0 | ×0 | The budget `&lt;factory home>/machine.yaml` sets, the defaults for what it leaves out. | `packages/agent-factory/src/pool/core-budget.ts:97-102` |

<a id="interface-CoreRequest"></a>

**`CoreRequest`** · `packages/agent-factory/src/pool/core-budget.ts:48` · type · ×2 files · ×2 uses

```ts
export type CoreRequest
```

A browser is never booked.

<a id="interface-isWaitingForCores"></a>

**`isWaitingForCores`** · `packages/agent-factory/src/pool/core-budget.ts:327-331` · function · ×2 files · ×2 uses

```ts
export async function isWaitingForCores(pids: readonly number[]): Promise<boolean>
```

Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now.

<a id="interface-runBookedAttached"></a>

**`runBookedAttached`** · `packages/agent-factory/src/pool/core-budget.ts:284-309` · function · ×2 files · ×2 uses

```ts
export async function runBookedAttached(argv: string[], request: CoreRequest, folder?: string): Promise<number>
```

`runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's exit code, 128 + the signal that ended it.

<a id="interface-runBooked"></a>

**`runBooked`** · `packages/agent-factory/src/pool/core-budget.ts:260-281` · function · ×1 files · ×1 uses

```ts
export async function runBooked(argv: string[], request: CoreRequest, options: BookedOptions): Promise<CommandResult & { usage: MachineUsage }>
```

Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command.

<a id="interface-BookedOptions"></a>

**`BookedOptions`** · `packages/agent-factory/src/pool/core-budget.ts:61-68` · type · ×0 files · ×0 uses

```ts
export type BookedOptions
```

<a id="interface-CoreClaim"></a>

**`CoreClaim`** · `packages/agent-factory/src/pool/core-budget.ts:71` · type · ×0 files · ×0 uses

```ts
export type CoreClaim
```

What the decision sees of a booking: the cores it holds, or wants while it waits.

<a id="interface-CoresLook"></a>

**`CoresLook`** · `packages/agent-factory/src/pool/core-budget.ts:52-59` · type · ×0 files · ×0 uses

```ts
export type CoresLook
```

<a id="interface-MachineBudget"></a>

**`MachineBudget`** · `packages/agent-factory/src/pool/core-budget.ts:50` · type · ×0 files · ×0 uses

```ts
export type MachineBudget
```

<a id="interface-OVERTAKING_LIMIT_MS"></a>

**`OVERTAKING_LIMIT_MS`** · `packages/agent-factory/src/pool/core-budget.ts:38` · constant · ×0 files · ×0 uses

```ts
export const OVERTAKING_LIMIT_MS
```

How long a waiter may be overtaken: from then on nothing younger starts where that would delay it.

<a id="interface-SLOT_HELD_ENV"></a>

**`SLOT_HELD_ENV`** · `packages/agent-factory/src/pool/core-budget.ts:35` · constant · ×0 files · ×0 uses

```ts
export const SLOT_HELD_ENV
```

<a id="interface-TEST_JOBS_ENV"></a>

**`TEST_JOBS_ENV`** · `packages/agent-factory/src/pool/core-budget.ts:34` · constant · ×0 files · ×0 uses

```ts
export const TEST_JOBS_ENV
```

<a id="interface-claimsToStart"></a>

**`claimsToStart`** · `packages/agent-factory/src/pool/core-budget.ts:139-160` · function · ×0 files · ×0 uses

```ts
export function claimsToStart<Claim extends CoreClaim>(
  budget: MachineBudget,
  held: readonly CoreClaim[],
  waiting: readonly Claim[],
  nowMs: number,
  liveBrowsers: number,
): Claim[]
```

The waiting claims that may start now, each with the cores it gets.
- Checks, then merges, then agents, the oldest first within each; one that cannot start lets the next ones pass
- Nothing passes a claim that waited longer than `OVERTAKING_LIMIT_MS` where that would delay it, unless it is older

<a id="interface-lookCores"></a>

**`lookCores`** · `packages/agent-factory/src/pool/core-budget.ts:312-324` · function · ×0 files · ×0 uses

```ts
export async function lookCores(browserGroup = sliceControlGroup(BROWSER_SLICE)): Promise<CoresLook>
```

Who holds cores, who waits for them and which browsers live now.

<a id="interface-readMachineBudget"></a>

**`readMachineBudget`** · `packages/agent-factory/src/pool/core-budget.ts:97-102` · function · ×0 files · ×0 uses

```ts
export function readMachineBudget(): MachineBudget
```

The budget `<factory home>/machine.yaml` sets, the defaults for what it leaves out.
