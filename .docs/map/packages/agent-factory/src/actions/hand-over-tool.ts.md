# `packages/agent-factory/src/actions/hand-over-tool.ts`

The tools an agent thread hands over its result with, one per contract of `agent-definitions/contracts`, and what only…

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
| [`HAND_OVER_TOOLS`](#interface-HAND_OVER_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/hand-over-tool.ts:68` |
| [`HAND_OVER_CHECKS`](#interface-HAND_OVER_CHECKS) | constant | ×0 | ×0 | The checks of the receivers no schema can express, by contract name; a contract without one has none. | `packages/agent-factory/src/actions/hand-over-tool.ts:32-41` |

<a id="interface-HAND_OVER_TOOLS"></a>

**`HAND_OVER_TOOLS`** · `packages/agent-factory/src/actions/hand-over-tool.ts:68` · constant · ×2 files · ×2 uses

```ts
export const HAND_OVER_TOOLS: readonly AgentTool[]
```

<a id="interface-HAND_OVER_CHECKS"></a>

**`HAND_OVER_CHECKS`** · `packages/agent-factory/src/actions/hand-over-tool.ts:32-41` · constant · ×0 files · ×0 uses

```ts
export const HAND_OVER_CHECKS: ReadonlyMap<string, HandOverCheck<unknown>>
```

The checks of the receivers no schema can express, by contract name; a contract without one has none.
