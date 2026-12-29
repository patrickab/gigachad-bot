# `packages/agent-factory/src/plan/message-kinds.ts`

Decides who can message whom across a repository's plans and between orchestrators and their supervisors.

A message pool is a group of agents that can write to each other. This file defines the `repository` pool (supervisors of live plans and the planner), the `plan` pools (orchestrators of a plan's waves and of waves linked with them) and each orchestrator's pool with its supervisor, and collects them with the other pool kinds. Membership is computed from plans, goal links and waves at each call; nothing is stored.

Consumes:
- Who a session is, who supervises and which plans are live (`plan-supervisors.ts`)
- Chains of linked waves (`wave/wave-links.ts`) and the orchestrator question records (`wave/wave-questions.ts`)
- The pool kinds of coders (`coder-kind.ts`) and of wave agents and architects (`run-kinds.ts`)

Provides:
- `MESSAGE_KINDS`: every pool kind of the factory, in the order an agent's pools are listed
- Where a message to an ended supervisor or orchestrator goes instead: the plan's successor supervisor, or the orchestrator that took over a goal
- Records a question an orchestrator asks its supervisor, and its answer, in the wave when the message is stored

Invariants:
- Whatever cannot be read rejects; only what was removed counts as gone
- Wave ids are unique on the machine, plan and goal ids only within one brainstorm, so the brainstorm of a `plan` pool comes from the wave asking or asked about, never from the pool's name
- `onStored` holds up later messages of the machine: it only records and never posts or asks the pools
- An ended wave's own pool has no members, yet its supervisor stays reachable there so the wave's last message does not go back

Facts:
- The planner reads its messages at its next run; a message starts none
- A removed wave has nothing left to record, and that case is ignored
- A person's message to the orchestrator marks an open question from before the pools as answered
- Brainstorms of open waves are searched too, since an older release may have left no other trace of one

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](coder-kind.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](run-kinds.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MESSAGE_KINDS`](#interface-MESSAGE_KINDS) | constant | ×3 | ×3 | Every kind of pool of the factory, in the order an agent's pools are listed. | `packages/agent-factory/src/plan/message-kinds.ts:305` |
| [`supervisorIn`](plan-supervisors.ts.md#interface-supervisorIn) | re-export | ×1 | ×1 | from packages/agent-factory/src/plan/plan-supervisors.ts | `packages/agent-factory/src/plan/message-kinds.ts:29` |

<a id="interface-MESSAGE_KINDS"></a>

**`MESSAGE_KINDS`** · `packages/agent-factory/src/plan/message-kinds.ts:305` · constant · ×3 files · ×3 uses

```ts
export const MESSAGE_KINDS: readonly PoolKind[]
```

Every kind of pool of the factory, in the order an agent's pools are listed.

<a id="interface-supervisorIn"></a>

**`supervisorIn`** · `packages/agent-factory/src/plan/message-kinds.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md#interface-supervisorIn)
