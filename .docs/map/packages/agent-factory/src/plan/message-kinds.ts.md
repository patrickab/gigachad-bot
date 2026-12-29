# `packages/agent-factory/src/plan/message-kinds.ts`

Who is in the factory's message pools `repository`, `plan` and `orchestrator` (contracts factory-pools, pool-inboxes…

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
