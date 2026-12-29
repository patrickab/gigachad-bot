# `packages/agent-factory/src/plan/coder-kind.ts`

Decides who can message whom in a coder's private pool: the coder of a task and its orchestrator or supervisor.

A message pool is a group of agents that can write to each other. Membership is computed at each call from the task, its wave and the asking session, so agents can reach exactly the partner who answers for the task and nothing has to be kept up to date.

Consumes:
- Who a session is and who supervises a pool (`plan-supervisors.ts`)
- Pool name, addresses and partner of a coder from `wave/coder-seat.ts`, so this kind and whoever sends agree
- Task records, the last recorded factory state of a task and the folded wave records

Provides:
- The `coder` pool kind: the seats of a session, the members of a pool and whether an address is a member or ended
- A message to an ended coder names its partner as the one in charge, as long as the partner is still a member

Invariants:
- A wave's coder has ended once its wave is final or its task is done, dropped or deleted; a lone task's coder ends only with its deletion
- A supervisor stays a member after the wave ended, so the coder's last message does not go back; an orchestrator does not
- Whatever cannot be read rejects; only what was removed counts as gone

Facts:
- An ended coder's pool lists no members and gives the coder and its partner no seat
- In the pool of a removed task or wave a coder address is answered as ended with nobody in charge, any other as unknown
- A supervisor's seats for lone tasks come from the task index alone, so no session log is read for them
- A coder whose task is in a final state but not ended (e.g. a finished lone task) is listed only on query, and a message sets it to work again
- A started task without a recorded state reads as `running`

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/message-kinds.ts`](message-kinds.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`coderKind`](#interface-coderKind) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/coder-kind.ts:154-193` |

<a id="interface-coderKind"></a>

**`coderKind`** · `packages/agent-factory/src/plan/coder-kind.ts:154-193` · constant · ×1 files · ×1 uses

```ts
export const coderKind: PoolKind
```
