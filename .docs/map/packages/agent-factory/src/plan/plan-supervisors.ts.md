# `packages/agent-factory/src/plan/plan-supervisors.ts`

Answers which session supervises a plan or wave, which plans are live, and what role a session holds for messaging.

Message pools, planner reports and fix waves all need the same answers about who is responsible; this file is their one home and only reads.

Consumes:
- Plan records, plan stores, wave records, thread records and task records
- The current planner run and the engine threads of an agent's session

Provides:
- What a session is for the message pools: supervisor, orchestrator, planner, coder, reviewer, architect or nothing
- The supervisor of a private pool (`orchestrator/`, `coder/`, `architect/`), of a plan and of a wave
- The live plans (neither landed nor cancelled, drafts and parked ones included) and the plan record that claims a store

Invariants:
- A plan is supervised by the session its record names first
- A wave is supervised by the supervisor of the plan that claims its store, else by the session that declared it
- An unreadable record or wave throws: it never reads as an ended plan

Facts:
- A replaced engine thread of an orchestrator or coder holds no seat; a thread its session does not name yet has just started and holds one
- A session without a thread record is a coder when a task names it, else a supervisor
- A planner thread has a seat only while its run is the current one and has not ended
- One supervisor lookup caches what it reads, so it serves one computation, not a long-lived process
- Plan names are not unique: the claiming record wins over a name match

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
- [`packages/agent-factory/src/notify/planner-report.ts`](../notify/planner-report.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](coder-kind.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](run-kinds.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`supervisorIn`](#interface-supervisorIn) | function | ×4 | ×4 | The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out. | `packages/agent-factory/src/plan/plan-supervisors.ts:81-91` |
| [`supervisorOf`](#interface-supervisorOf) | constant | ×4 | ×5 | The session that supervises the plan: the one the factory starts it as. | `packages/agent-factory/src/plan/plan-supervisors.ts:94` |
| [`livePlans`](#interface-livePlans) | function | ×3 | ×5 | Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order. | `packages/agent-factory/src/plan/plan-supervisors.ts:103-115` |
| [`seatHolder`](#interface-seatHolder) | function | ×3 | ×6 |  | `packages/agent-factory/src/plan/plan-supervisors.ts:48-78` |
| [`waveSupervisorLookup`](#interface-waveSupervisorLookup) | function | ×3 | ×3 | Answers which session supervises a wave, null for none; one lookup reads each plan once. | `packages/agent-factory/src/plan/plan-supervisors.ts:124-144` |
| [`supervisedPlans`](#interface-supervisedPlans) | function | ×2 | ×2 | The plan records `session` supervises, in the order they were added. | `packages/agent-factory/src/plan/plan-supervisors.ts:97-100` |
| [`planOfStore`](#interface-planOfStore) | function | ×1 | ×2 | The record of the plan that claims `store`, else the first one of its name: names are not unique. | `packages/agent-factory/src/plan/plan-supervisors.ts:118-121` |
| [`SeatHolder`](#interface-SeatHolder) | type | ×0 | ×0 | What a session is for the pools; null: an agent without a seat. | `packages/agent-factory/src/plan/plan-supervisors.ts:33-40` |

<a id="interface-supervisorIn"></a>

**`supervisorIn`** · `packages/agent-factory/src/plan/plan-supervisors.ts:81-91` · function · ×4 files · ×4 uses

```ts
export async function supervisorIn(pool: string): Promise<string | null>
```

The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out.

<a id="interface-supervisorOf"></a>

**`supervisorOf`** · `packages/agent-factory/src/plan/plan-supervisors.ts:94` · constant · ×4 files · ×5 uses

```ts
export const supervisorOf
```

The session that supervises the plan: the one the factory starts it as.

<a id="interface-livePlans"></a>

**`livePlans`** · `packages/agent-factory/src/plan/plan-supervisors.ts:103-115` · function · ×3 files · ×5 uses

```ts
export async function livePlans(brainstorm: Brainstorm, plans: readonly Item[]): Promise<Item[]>
```

Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order.

<a id="interface-seatHolder"></a>

**`seatHolder`** · `packages/agent-factory/src/plan/plan-supervisors.ts:48-78` · function · ×3 files · ×6 uses

```ts
export async function seatHolder(session: SessionId): Promise<SeatHolder>
```

<a id="interface-waveSupervisorLookup"></a>

**`waveSupervisorLookup`** · `packages/agent-factory/src/plan/plan-supervisors.ts:124-144` · function · ×3 files · ×3 uses

```ts
export function waveSupervisorLookup(): (wave: Pick<WaveFold, "plan" | "origin">) => Promise<string | null>
```

Answers which session supervises a wave, null for none; one lookup reads each plan once.

<a id="interface-supervisedPlans"></a>

**`supervisedPlans`** · `packages/agent-factory/src/plan/plan-supervisors.ts:97-100` · function · ×2 files · ×2 uses

```ts
export async function supervisedPlans(brainstorm: Brainstorm, session: string): Promise<Item[]>
```

The plan records `session` supervises, in the order they were added.

<a id="interface-planOfStore"></a>

**`planOfStore`** · `packages/agent-factory/src/plan/plan-supervisors.ts:118-121` · function · ×1 files · ×2 uses

```ts
export function planOfStore(plans: readonly Item[], store: string): Item | undefined
```

The record of the plan that claims `store`, else the first one of its name: names are not unique.

<a id="interface-SeatHolder"></a>

**`SeatHolder`** · `packages/agent-factory/src/plan/plan-supervisors.ts:33-40` · type · ×0 files · ×0 uses

```ts
export type SeatHolder
```

What a session is for the pools; null: an agent without a seat.
