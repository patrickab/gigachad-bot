# `packages/agent-factory/src/pool/core-budget.ts`

Shares the machine's processor cores among heavy commands: each waits its turn, then runs on the cores it booked.

Many agents and merges run tests on one machine at once; without a common budget they would slow each other down. There is no central scheduler: every waiting process looks at the shared bookings, and whichever gets the lock gives cores to all waiters that may start by the common rule. Test runs, gates (the checks before a merge) and the measured commands of agents pass through here; an agent whose test keeps failing slowly gets a hint here.

Consumes:
- The machine-settings package for the cores, the reserved cores, the size of a suite and how many suites run at once; read at every look
- Recorded sizes for checks and probes; suites and measurements take the configured suite size
- The measured runner, which records the wait and enforces the cores through a systemd user scope; where none can be started, the command runs without a limit
- The recorded command facts and the stuck-test rule of `test-streaks.ts`, for the hint

Provides:
- A command run on its booked cores, with the core count in `FACTORY_TEST_JOBS`
- The same for a command line on the caller's own streams, answering its exit code or 128 plus the signal, with a line on stderr when the booked cores were not enforced
- For that command line only, a line on stderr when its cores are not held at once (the cores, the commands holding cores and those ahead) and another when it got them
- For that command line only, a test report file in `FACTORY_TEST_REPORT`, and one hint line on stderr after the run that makes a stuck-test report due
- A pure decision on which waiters may start
- A look at who holds cores and who waits

Invariants:
- A booking gets its cores only under `budget.lock`, after the decision was made again there
- A granter rewrites only bookings that still wait: a held one is removed without the lock, one that may still wait under it, else a granter that has read it could write it again
- A command inside a booked one books nothing: waiting for cores its parent holds could deadlock
- A measurement never starts beside another booked command, nor another command beside it
- An older claim is never held up by a younger one that waited past its limit
- The hint and facts that cannot be read never change the command's exit code
- A command that starts at once writes nothing about cores, and nothing here writes to stdout

State:
- `<factory home>/core-budget/bookings/` holds one file per booking, waiting while its `gotAt` is null

Facts:
- A waiting booking without `takesGrants` comes from an older release whose process never reads a grant: it is granted nothing and left out of the order, and starts itself under the same lock
- A wait that ends without cores while another live process keeps the lock removes its booking without the lock after 60 seconds, so `stop` can take that long to answer
- A wait stopped or killed before its cores are granted records no command fact, so the facts do not show it
- A booking of an older release has no `command`, so the wait line cannot name it
- A granted waiter notices at its next look, up to a second later
- Turns: checks first, then merges, then agents, the oldest first within each; a waiter that cannot start lets the next ones pass
- After 1 minute of waiting for a suite, 10 minutes for any other use, nothing younger may start where that would delay the waiter, unless its booking lacks `takesGrants`
- A nested command (`FACTORY_SLOT_HELD` set) runs at once, without a limit of its own, its usage figures are all null, and it gets no report file of its own
- The line about unenforced cores comes after the command ended, since a scope can start and still lack the quota; a run that captures output has it in no output, only `limited` tells
- An invalid machine file makes waiting and new commands fail, not fall back to the defaults, which are the machine-settings package's
- A request larger than the bookable cores is cut to them, so it does not wait forever
- A booking belongs to a pid and its start time; whoever reads the bookings removes those of dead processes
- Browsers book nothing and take no cores from commands
- The hint needs a fact with a task, so a session that is no task's agent gets none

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
| [`CoreRequest`](#interface-CoreRequest) | type | ×2 | ×2 | A browser is never booked. | `packages/agent-factory/src/pool/core-budget.ts:50` |
| [`isWaitingForCores`](#interface-isWaitingForCores) | function | ×2 | ×2 | Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now. | `packages/agent-factory/src/pool/core-budget.ts:390-394` |
| [`runBookedAttached`](#interface-runBookedAttached) | function | ×2 | ×2 | `runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's… | `packages/agent-factory/src/pool/core-budget.ts:316-362` |
| [`runBooked`](#interface-runBooked) | function | ×1 | ×1 | Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command. | `packages/agent-factory/src/pool/core-budget.ts:288-310` |
| [`BookedOptions`](#interface-BookedOptions) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:61-68` |
| [`CoreClaim`](#interface-CoreClaim) | type | ×0 | ×0 | What the decision sees of a booking: the cores it holds, or wants while it waits. | `packages/agent-factory/src/pool/core-budget.ts:71` |
| [`CoresLook`](#interface-CoresLook) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:54-59` |
| [`MachineBudget`](#interface-MachineBudget) | type | ×0 | ×0 |  | `packages/agent-factory/src/pool/core-budget.ts:52` |
| [`claimsToStart`](#interface-claimsToStart) | function | ×0 | ×0 | The waiting claims that may start now, each with the cores it gets. | `packages/agent-factory/src/pool/core-budget.ts:110-130` |
| [`lookCores`](#interface-lookCores) | function | ×0 | ×0 | Who holds cores and who waits for them now. | `packages/agent-factory/src/pool/core-budget.ts:378-387` |
| [`overtakingLimitMs`](#interface-overtakingLimitMs) | function | ×0 | ×0 | How long a claim may be overtaken. A suite's is short: it needs many cores free at once, which small commands keep… | `packages/agent-factory/src/pool/core-budget.ts:133-135` |

<a id="interface-CoreRequest"></a>

**`CoreRequest`** · `packages/agent-factory/src/pool/core-budget.ts:50` · type · ×2 files · ×2 uses

```ts
export type CoreRequest
```

A browser is never booked.

<a id="interface-isWaitingForCores"></a>

**`isWaitingForCores`** · `packages/agent-factory/src/pool/core-budget.ts:390-394` · function · ×2 files · ×2 uses

```ts
export async function isWaitingForCores(pids: readonly number[]): Promise<boolean>
```

Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now.

<a id="interface-runBookedAttached"></a>

**`runBookedAttached`** · `packages/agent-factory/src/pool/core-budget.ts:316-362` · function · ×2 files · ×2 uses

```ts
export async function runBookedAttached(argv: string[], request: CoreRequest, folder?: string): Promise<number>
```

`runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's exit code, 128 + the signal that ended it.
When the booked cores were not enforced, a line on stderr says so once the command ended: only then it is known.

<a id="interface-runBooked"></a>

**`runBooked`** · `packages/agent-factory/src/pool/core-budget.ts:288-310` · function · ×1 files · ×1 uses

```ts
export async function runBooked(argv: string[], request: CoreRequest, options: BookedOptions): Promise<MeasuredResult>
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

**`CoresLook`** · `packages/agent-factory/src/pool/core-budget.ts:54-59` · type · ×0 files · ×0 uses

```ts
export type CoresLook
```

<a id="interface-MachineBudget"></a>

**`MachineBudget`** · `packages/agent-factory/src/pool/core-budget.ts:52` · type · ×0 files · ×0 uses

```ts
export type MachineBudget
```

<a id="interface-claimsToStart"></a>

**`claimsToStart`** · `packages/agent-factory/src/pool/core-budget.ts:110-130` · function · ×0 files · ×0 uses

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

<a id="interface-lookCores"></a>

**`lookCores`** · `packages/agent-factory/src/pool/core-budget.ts:378-387` · function · ×0 files · ×0 uses

```ts
export async function lookCores(): Promise<CoresLook>
```

Who holds cores and who waits for them now.

<a id="interface-overtakingLimitMs"></a>

**`overtakingLimitMs`** · `packages/agent-factory/src/pool/core-budget.ts:133-135` · function · ×0 files · ×0 uses

```ts
export function overtakingLimitMs(use: CoreRequest["use"]): number
```

How long a claim may be overtaken. A suite's is short: it needs many cores free at once, which small commands keep taking.
