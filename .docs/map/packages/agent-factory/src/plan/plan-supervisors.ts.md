# `packages/agent-factory/src/plan/plan-supervisors.ts`

Which session supervises a plan, a wave or a private message pool, which plans are live, and what a session is for the…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](planner.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/notify/older-plan-messages.ts`](../notify/older-plan-messages.ts.md)
- [`packages/agent-factory/src/notify/planner-report.ts`](../notify/planner-report.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](coder-kind.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](plan-fix-waves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`supervisorOf`](#interface-supervisorOf) | constant | ×5 | ×6 | The session that supervises the plan: the one the factory starts it as. | `packages/agent-factory/src/plan/plan-supervisors.ts:94` |
| [`livePlans`](#interface-livePlans) | function | ×3 | ×5 | Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order. | `packages/agent-factory/src/plan/plan-supervisors.ts:103-116` |
| [`supervisorIn`](#interface-supervisorIn) | function | ×3 | ×3 | The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out. | `packages/agent-factory/src/plan/plan-supervisors.ts:85-91` |
| [`waveSupervisorLookup`](#interface-waveSupervisorLookup) | function | ×3 | ×3 | Answers which session supervises a wave, null for none; one lookup reads each plan once. | `packages/agent-factory/src/plan/plan-supervisors.ts:125-145` |
| [`seatHolder`](#interface-seatHolder) | function | ×2 | ×4 |  | `packages/agent-factory/src/plan/plan-supervisors.ts:56-82` |
| [`unlessRemoved`](#interface-unlessRemoved) | function | ×2 | ×4 | What `read` answers, null when what it names was removed. | `packages/agent-factory/src/plan/plan-supervisors.ts:41-48` |
| [`planOfStore`](#interface-planOfStore) | function | ×1 | ×2 | The record of the plan that claims `store`, else the first one of its name: names are not unique. | `packages/agent-factory/src/plan/plan-supervisors.ts:119-122` |
| [`supervisedPlans`](#interface-supervisedPlans) | function | ×1 | ×1 | The plan records `session` supervises, in the order they were added. | `packages/agent-factory/src/plan/plan-supervisors.ts:97-100` |
| [`SeatHolder`](#interface-SeatHolder) | type | ×0 | ×0 | What a session is for the pools; null: an agent without a seat. | `packages/agent-factory/src/plan/plan-supervisors.ts:33-38` |

<a id="interface-supervisorOf"></a>

**`supervisorOf`** · `packages/agent-factory/src/plan/plan-supervisors.ts:94` · constant · ×5 files · ×6 uses

```ts
export const supervisorOf
```

The session that supervises the plan: the one the factory starts it as.

<a id="interface-livePlans"></a>

**`livePlans`** · `packages/agent-factory/src/plan/plan-supervisors.ts:103-116` · function · ×3 files · ×5 uses

```ts
export async function livePlans(brainstorm: Brainstorm, plans: readonly Item[]): Promise<Item[]>
```

Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order.

<a id="interface-supervisorIn"></a>

**`supervisorIn`** · `packages/agent-factory/src/plan/plan-supervisors.ts:85-91` · function · ×3 files · ×3 uses

```ts
export async function supervisorIn(pool: string): Promise<string | null>
```

The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out.

<a id="interface-waveSupervisorLookup"></a>

**`waveSupervisorLookup`** · `packages/agent-factory/src/plan/plan-supervisors.ts:125-145` · function · ×3 files · ×3 uses

```ts
export function waveSupervisorLookup(): (wave: Pick<WaveFold, "plan" | "origin">) => Promise<string | null>
```

Answers which session supervises a wave, null for none; one lookup reads each plan once.

<a id="interface-seatHolder"></a>

**`seatHolder`** · `packages/agent-factory/src/plan/plan-supervisors.ts:56-82` · function · ×2 files · ×4 uses

```ts
export async function seatHolder(session: SessionId): Promise<SeatHolder>
```

<a id="interface-unlessRemoved"></a>

**`unlessRemoved`** · `packages/agent-factory/src/plan/plan-supervisors.ts:41-48` · function · ×2 files · ×4 uses

```ts
export async function unlessRemoved<T>(read: Promise<T>): Promise<T | null>
```

What `read` answers, null when what it names was removed.

<a id="interface-planOfStore"></a>

**`planOfStore`** · `packages/agent-factory/src/plan/plan-supervisors.ts:119-122` · function · ×1 files · ×2 uses

```ts
export function planOfStore(plans: readonly Item[], store: string): Item | undefined
```

The record of the plan that claims `store`, else the first one of its name: names are not unique.

<a id="interface-supervisedPlans"></a>

**`supervisedPlans`** · `packages/agent-factory/src/plan/plan-supervisors.ts:97-100` · function · ×1 files · ×1 uses

```ts
export async function supervisedPlans(brainstorm: Brainstorm, session: string): Promise<Item[]>
```

The plan records `session` supervises, in the order they were added.

<a id="interface-SeatHolder"></a>

**`SeatHolder`** · `packages/agent-factory/src/plan/plan-supervisors.ts:33-38` · type · ×0 files · ×0 uses

```ts
export type SeatHolder
```

What a session is for the pools; null: an agent without a seat.
