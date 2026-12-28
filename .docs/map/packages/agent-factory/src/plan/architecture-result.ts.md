# `packages/agent-factory/src/plan/architecture-result.ts`

Checks what a plan's architect hands over: its decisions and that every contract it names exists.

The shape of the hand-over is the `architect_done` contract in `agents/contracts`; this check adds what a schema cannot express. It runs when the architect calls the tool, so the architect can still correct a refused call.

Consumes:
- The `architect_done` contract of `agent-definitions/contracts`
- The thread's `architectPlan` value, which names the plan store whose contracts are looked up

Provides:
- A refusal (`invalid`) for no decision, a blank decision or reason, and a contract name the store lacks

Facts:
- The specification ids in the answer are not checked here against the plan's specifications

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](../wave/orchestration-closing.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkArchitectDone`](#interface-checkArchitectDone) | constant | ×2 | ×2 |  | `packages/agent-factory/src/plan/architecture-result.ts:9-17` |

<a id="interface-checkArchitectDone"></a>

**`checkArchitectDone`** · `packages/agent-factory/src/plan/architecture-result.ts:9-17` · constant · ×2 files · ×2 uses

```ts
export const checkArchitectDone
```
