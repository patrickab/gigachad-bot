# `packages/agent-factory/src/pool/test-slots.ts`

Limits how many test and gate runs execute at once on the machine, across every repository the factory serves.

Several agents test at the same time, and each test run would otherwise take all cores. Merge gates and the `factory slot` command wait here for a free place, and a test command learns how many jobs it may start.

Consumes:
- The slot queue of pool.ts, one pool per queue under the factory home
- `FACTORY_SLOTS` and `FACTORY_GATE_SLOTS` as size overrides
- The measured run of a command, for `factory slot`

Provides:
- Two queues: tests, sized by cores, and gates (the checks after a coder's turn), sized by memory
- `FACTORY_TEST_JOBS` and `FACTORY_SLOT_HELD` in the environment of a command that holds a test slot
- Whether given processes, or children of them, currently wait in a queue
- One command fact of use `probe` per `factory slot` command, also when it runs in a borrowed folder

Invariants:
- A process with `FACTORY_SLOT_HELD` set takes no test slot and is not measured: a nested run would wait for its own parent and is part of its measurement
- Factory gate runs go before an agent's `factory slot` run

State:
- Slot locks and queue markers under `<factory home>/test-slots` and `<factory home>/gates-slots`

Facts:
- A held slot is `<n>/hold`, never `<n>.lock`: that name belongs to older flock holds, and the two must not misread each other during a deploy
- A wait ended by its stop condition answers like a killed command
- A `factory slot` command writes to the caller's own streams; signals are forwarded to it, and a signalled end exits 128 plus the signal number
- A command run in another folder than the caller's gets that folder as `PWD` too, else it would inherit the caller's
- An already set `FACTORY_TEST_JOBS` is left as it is

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/pool/pool.ts`](pool.ts.md)

## Imported by

- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`slotWaitingFor`](#interface-slotWaitingFor) | function | ×2 | ×2 | Which queue one of `pids` waits for now, null when none. | `packages/agent-factory/src/pool/test-slots.ts:92-95` |
| [`runInSlot`](#interface-runInSlot) | function | ×1 | ×1 | `factory slot -- &lt;command...>`: runs `argv` holding a slot (directly with `FACTORY_SLOT_HELD` set); its exit code. | `packages/agent-factory/src/pool/test-slots.ts:98-122` |
| [`slotPool`](#interface-slotPool) | function | ×1 | ×2 | The queue `name` as this process's environment configures it. | `packages/agent-factory/src/pool/test-slots.ts:49-56` |
| [`withSlot`](#interface-withSlot) | function | ×1 | ×1 | Runs `run` holding a slot, with the pool's `env` for its command; a wait that `stop()` ends answers as a killed command. | `packages/agent-factory/src/pool/test-slots.ts:73-82` |
| [`SLOT_HELD_ENV`](#interface-SLOT_HELD_ENV) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/test-slots.ts:18` |
| [`SlotPool`](#interface-SlotPool) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pool/test-slots.ts:24-33` |
| [`TEST_JOBS_ENV`](#interface-TEST_JOBS_ENV) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/test-slots.ts:17` |
| [`slotCounts`](#interface-slotCounts) | function | ×0 | ×0 | Each queue's size (`poolSize`): tests by cores, gates by memory (one `tsc` is about 1 GB). | `packages/agent-factory/src/pool/test-slots.ts:41-46` |
| [`slotWaiting`](#interface-slotWaiting) | function | ×0 | ×0 | Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits in the queue of `slots` now. | `packages/agent-factory/src/pool/test-slots.ts:85-89` |
| [`takeSlot`](#interface-takeSlot) | function | ×0 | ×0 | Holds a free slot once this taker's queue turn came (`isGate` goes before `factory slot` runs): its release, or null… | `packages/agent-factory/src/pool/test-slots.ts:64-68` |

<a id="interface-slotWaitingFor"></a>

**`slotWaitingFor`** · `packages/agent-factory/src/pool/test-slots.ts:92-95` · function · ×2 files · ×2 uses

```ts
export async function slotWaitingFor(pids: readonly number[]): Promise<SlotName | null>
```

Which queue one of `pids` waits for now, null when none.

<a id="interface-runInSlot"></a>

**`runInSlot`** · `packages/agent-factory/src/pool/test-slots.ts:98-122` · function · ×1 files · ×1 uses

```ts
export async function runInSlot(argv: string[], slots: SlotPool = slotPool()): Promise<number>
```

`factory slot -- <command...>`: runs `argv` holding a slot (directly with `FACTORY_SLOT_HELD` set); its exit code.

<a id="interface-slotPool"></a>

**`slotPool`** · `packages/agent-factory/src/pool/test-slots.ts:49-56` · function · ×1 files · ×2 uses

```ts
export function slotPool(name: SlotName = "test", env: Env = process.env): SlotPool
```

The queue `name` as this process's environment configures it.

<a id="interface-withSlot"></a>

**`withSlot`** · `packages/agent-factory/src/pool/test-slots.ts:73-82` · function · ×1 files · ×1 uses

```ts
export async function withSlot(slots: SlotPool, stop: () => boolean, run: (env: Record<string, string>) => Promise<CommandResult>): Promise<CommandResult>
```

Runs `run` holding a slot, with the pool's `env` for its command; a wait that `stop()` ends answers as a killed command.

<a id="interface-SLOT_HELD_ENV"></a>

**`SLOT_HELD_ENV`** · `packages/agent-factory/src/pool/test-slots.ts:18` · constant · ×0 files · ×0 uses

```ts
export const SLOT_HELD_ENV
```

<a id="interface-SlotPool"></a>

**`SlotPool`** · `packages/agent-factory/src/pool/test-slots.ts:24-33` · interface · ×0 files · ×0 uses

```ts
export interface SlotPool
```

<a id="interface-TEST_JOBS_ENV"></a>

**`TEST_JOBS_ENV`** · `packages/agent-factory/src/pool/test-slots.ts:17` · constant · ×0 files · ×0 uses

```ts
export const TEST_JOBS_ENV
```

<a id="interface-slotCounts"></a>

**`slotCounts`** · `packages/agent-factory/src/pool/test-slots.ts:41-46` · function · ×0 files · ×0 uses

```ts
export function slotCounts(env: Env, cores: number, memoryBytes: number): Record<SlotName, number>
```

Each queue's size (`poolSize`): tests by cores, gates by memory (one `tsc` is about 1 GB).

<a id="interface-slotWaiting"></a>

**`slotWaiting`** · `packages/agent-factory/src/pool/test-slots.ts:85-89` · function · ×0 files · ×0 uses

```ts
export async function slotWaiting(pids: readonly number[], slots: SlotPool): Promise<boolean>
```

Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits in the queue of `slots` now.

<a id="interface-takeSlot"></a>

**`takeSlot`** · `packages/agent-factory/src/pool/test-slots.ts:64-68` · function · ×0 files · ×0 uses

```ts
export async function takeSlot(slots: SlotPool, stop: () => boolean = () => false, isGate = false): Promise<(() => Promise<void>) | null>
```

Holds a free slot once this taker's queue turn came (`isGate` goes before `factory slot` runs): its release, or null when `stop()` ended the wait.
