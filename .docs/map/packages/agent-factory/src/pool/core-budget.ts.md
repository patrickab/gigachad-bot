# `packages/agent-factory/src/pool/core-budget.ts`

Shares the machine's processor cores among heavy commands: each waits its turn, then runs on the cores it booked.

Many agents and merges run tests on one machine at once; without a common budget they would slow each other down. There is no central scheduler: every waiting process looks at the shared bookings, and whichever gets the lock gives cores to all waiters that may start by the common rule. An agent whose test keeps failing slowly gets a hint here.

Consumes:
- The machine-settings package for the cores, the reserved cores, the size of a suite and how many suites run at once; read at every look
- Recorded sizes for checks and probes (`core-sizes.ts`); suites and measurements take the configured suite size
- The measured runner, which records the wait and enforces the cores; where it cannot, the command runs without a limit
- The recorded command facts and the stuck-test rule of `test-streaks.ts`, for the hint

Provides:
- A command run on its booked cores, with the core count in its test-jobs environment variable
- The same for a command line on the caller's own streams, answering its exit code or 128 plus the signal, with a line on stderr when the booked cores were not enforced
- For that command line only, lines on stderr when it has to wait (naming holders and those ahead) and when it got its cores, and a hint after a run that makes a stuck-test report due
- A pure decision on which waiters may start
- Whether one of given processes, or a child of one, waits for cores now

Invariants:
- A booking gets its cores only under `budget.lock`, after the decision was made again there
- A granter rewrites only bookings that still wait: a held one is removed without the lock, a waiting one under it, else a granter that has read it could write it again
- A command inside a booked one (`FACTORY_SLOT_HELD`) books nothing: waiting for cores its parent holds could deadlock
- A measurement never starts beside another booked command, nor another command beside it
- A claim that waited past its limit is not delayed by a younger one; an older one may still pass it
- The hint and facts that cannot be read never change the command's exit code

State:
- `<factory home>/core-budget/bookings/` holds one file per booking, waiting while its `gotAt` is null

Facts:
- Turns: checks first, then merges, then agents, the oldest first within each; a waiter that cannot start lets the next ones pass
- The overtaking limit is 1 minute for a suite and 10 minutes for any other use
- A wait that ends without cores while the lock stays busy removes its booking without the lock after 60 seconds, so `stop` can take that long to answer
- A wait stopped before its cores are granted runs no command and records no command fact
- A nested command runs at once without a limit of its own, and its usage figures are all null
- The line about unenforced cores comes after the command ended, because only then is it known
- An invalid machine file makes waiting and new commands fail instead of falling back to defaults
- A request larger than the bookable cores is cut to them, so it does not wait forever
- A booking belongs to a pid and its start time; whoever reads the bookings removes those of dead processes
- Browsers book nothing and take no cores from commands

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](../base/machine-usage.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](core-sizes.ts.md)
- [`packages/agent-factory/src/pool/test-streaks.ts`](test-streaks.ts.md)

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
| [`isWaitingForCores`](#interface-isWaitingForCores) | function | ×2 | ×2 | Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now. | `packages/agent-factory/src/pool/core-budget.ts:364-368` |
| [`runBookedAttached`](#interface-runBookedAttached) | function | ×2 | ×2 | `runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's… | `packages/agent-factory/src/pool/core-budget.ts:302-348` |
| [`runBooked`](#interface-runBooked) | function | ×1 | ×1 | Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command. | `packages/agent-factory/src/pool/core-budget.ts:274-296` |
| [`BookedOptions`](#interface-BookedOptions) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:52-59` |
| [`CoreClaim`](#interface-CoreClaim) | type | ×0 | ×0 | What the decision sees of a booking: the cores it holds, or wants while it waits. | `packages/agent-factory/src/pool/core-budget.ts:62` |
| [`MachineBudget`](#interface-MachineBudget) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:50` |
| [`claimsToStart`](#interface-claimsToStart) | function | ×0 | ×0 | The waiting claims that may start now, each with the cores it gets. | `packages/agent-factory/src/pool/core-budget.ts:99-119` |
| [`overtakingLimitMs`](#interface-overtakingLimitMs) | function | ×0 | ×0 | How long a claim may be overtaken. A suite's is short: it needs many cores free at once, which small commands keep… | `packages/agent-factory/src/pool/core-budget.ts:122-124` |

<a id="interface-CoreRequest"></a>

**`CoreRequest`** · `packages/agent-factory/src/pool/core-budget.ts:48` · type · ×2 files · ×2 uses

```ts
export type CoreRequest
```

A browser is never booked.

<a id="interface-isWaitingForCores"></a>

**`isWaitingForCores`** · `packages/agent-factory/src/pool/core-budget.ts:364-368` · function · ×2 files · ×2 uses

```ts
export async function isWaitingForCores(pids: readonly number[]): Promise<boolean>
```

Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now.

<a id="interface-runBookedAttached"></a>

**`runBookedAttached`** · `packages/agent-factory/src/pool/core-budget.ts:302-348` · function · ×2 files · ×2 uses

```ts
export async function runBookedAttached(argv: string[], request: CoreRequest, folder?: string): Promise<number>
```

`runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's exit code, 128 + the signal that ended it.
When the booked cores were not enforced, a line on stderr says so once the command ended: only then it is known.

<a id="interface-runBooked"></a>

**`runBooked`** · `packages/agent-factory/src/pool/core-budget.ts:274-296` · function · ×1 files · ×1 uses

```ts
export async function runBooked(argv: string[], request: CoreRequest, options: BookedOptions): Promise<MeasuredResult>
```

Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command.

<a id="interface-BookedOptions"></a>

**`BookedOptions`** · `packages/agent-factory/src/pool/core-budget.ts:52-59` · type · ×0 files · ×0 uses

```ts
export type BookedOptions
```

<a id="interface-CoreClaim"></a>

**`CoreClaim`** · `packages/agent-factory/src/pool/core-budget.ts:62` · type · ×0 files · ×0 uses

```ts
export type CoreClaim
```

What the decision sees of a booking: the cores it holds, or wants while it waits.

<a id="interface-MachineBudget"></a>

**`MachineBudget`** · `packages/agent-factory/src/pool/core-budget.ts:50` · type · ×0 files · ×0 uses

```ts
export type MachineBudget
```

<a id="interface-claimsToStart"></a>

**`claimsToStart`** · `packages/agent-factory/src/pool/core-budget.ts:99-119` · function · ×0 files · ×0 uses

```ts
export function claimsToStart<Claim extends CoreClaim>(
  budget: MachineBudget,
  held: readonly CoreClaim[],
  waiting: readonly Claim[],
  nowMs: number,
): Claim[]
```

The waiting claims that may start now, each with the cores it gets.
- Checks, then merges, then agents, the oldest first within each; one that cannot start lets the next ones pass
- Nothing passes a claim that waited longer than its `overtakingLimitMs` where that would delay it, unless it is older

<a id="interface-overtakingLimitMs"></a>

**`overtakingLimitMs`** · `packages/agent-factory/src/pool/core-budget.ts:122-124` · function · ×0 files · ×0 uses

```ts
export function overtakingLimitMs(use: CoreRequest["use"]): number
```

How long a claim may be overtaken. A suite's is short: it needs many cores free at once, which small commands keep taking.
