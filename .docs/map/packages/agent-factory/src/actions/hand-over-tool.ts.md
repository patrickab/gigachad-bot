# `packages/agent-factory/src/actions/hand-over-tool.ts`

The tools with which an agent thread hands over its result, such as a verdict or a finished task

There is one tool per result contract of the agent definitions. Each call is checked against what the receiver of that contract requires beyond the schema, and an accepted result is stored with the session.

Consumes:
- The agent contracts of `agent-definitions/contracts`
- The thread record, for the session, its values and the contract version it was started with
- The receivers' checks in the plan, task, wave and scout code

Provides:
- One agent tool per contract, run in order, listed with the thread's own contract version
- The table of receiver checks by contract name

Invariants:
- A thread is listed and checked with the contract version it was started with
- A check no schema can express must stand in the checks table; a contract without an entry gets none

Facts:
- A call from a thread started without the tool is refused

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](../task/coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](../wave/finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](../wave/orchestration-closing.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HAND_OVER_TOOLS`](#interface-HAND_OVER_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/hand-over-tool.ts:66` |
| [`HAND_OVER_CHECKS`](#interface-HAND_OVER_CHECKS) | constant | ×0 | ×0 | The checks of the receivers no schema can express, by contract name; a contract without one has none. | `packages/agent-factory/src/actions/hand-over-tool.ts:32-41` |

<a id="interface-HAND_OVER_TOOLS"></a>

**`HAND_OVER_TOOLS`** · `packages/agent-factory/src/actions/hand-over-tool.ts:66` · constant · ×2 files · ×2 uses

```ts
export const HAND_OVER_TOOLS: readonly AgentTool[]
```

<a id="interface-HAND_OVER_CHECKS"></a>

**`HAND_OVER_CHECKS`** · `packages/agent-factory/src/actions/hand-over-tool.ts:32-41` · constant · ×0 files · ×0 uses

```ts
export const HAND_OVER_CHECKS: ReadonlyMap<string, HandOverCheck<unknown>>
```

The checks of the receivers no schema can express, by contract name; a contract without one has none.
