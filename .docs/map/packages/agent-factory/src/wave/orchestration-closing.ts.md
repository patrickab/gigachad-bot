# `packages/agent-factory/src/wave/orchestration-closing.ts`

Defines the closing an orchestrator ends its turn with, checks it and stores its decisions.

A wave's orchestrator reports what it built, decided and left open in one structured answer, which the plan's report and later agents read. The wave runner records the thread's typed answer through here.

Consumes:
- The wave's declaration and the plan's memory store

Provides:
- The closing's schema, used as a thread's output schema
- The checks of a closing and the decisions fact in the wave's own contract
- The decision schema and check the architect's answer shares

Facts:
- A refused closing leaves the thread's turn unclosed

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DECISION`](#interface-DECISION) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:20` |
| [`ORCHESTRATION_DONE_PARAMS`](#interface-ORCHESTRATION_DONE_PARAMS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:28-36` |
| [`ORCHESTRATION_DONE_TOOL`](#interface-ORCHESTRATION_DONE_TOOL) | constant | ×1 | ×8 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:15` |
| [`OrchestrationDoneParams`](#interface-OrchestrationDoneParams) | type | ×1 | ×1 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:37` |
| [`decisionEntries`](#interface-decisionEntries) | function | ×1 | ×1 | `tool`'s decisions; throws naming the first incomplete one. | `packages/agent-factory/src/wave/orchestration-closing.ts:59-66` |
| [`recordOrchestration`](#interface-recordOrchestration) | function | ×1 | ×1 | `orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers… | `packages/agent-factory/src/wave/orchestration-closing.ts:72-83` |

<a id="interface-DECISION"></a>

**`DECISION`** · `packages/agent-factory/src/wave/orchestration-closing.ts:20` · constant · ×1 files · ×1 uses

```ts
export const DECISION
```

<a id="interface-ORCHESTRATION_DONE_PARAMS"></a>

**`ORCHESTRATION_DONE_PARAMS`** · `packages/agent-factory/src/wave/orchestration-closing.ts:28-36` · constant · ×1 files · ×2 uses

```ts
export const ORCHESTRATION_DONE_PARAMS
```

<a id="interface-ORCHESTRATION_DONE_TOOL"></a>

**`ORCHESTRATION_DONE_TOOL`** · `packages/agent-factory/src/wave/orchestration-closing.ts:15` · constant · ×1 files · ×8 uses

```ts
export const ORCHESTRATION_DONE_TOOL
```

<a id="interface-OrchestrationDoneParams"></a>

**`OrchestrationDoneParams`** · `packages/agent-factory/src/wave/orchestration-closing.ts:37` · type · ×1 files · ×1 uses

```ts
export type OrchestrationDoneParams
```

<a id="interface-decisionEntries"></a>

**`decisionEntries`** · `packages/agent-factory/src/wave/orchestration-closing.ts:59-66` · function · ×1 files · ×1 uses

```ts
export function decisionEntries(decisions: WaveDecision[], tool: string): WaveDecision[]
```

`tool`'s decisions; throws naming the first incomplete one.

<a id="interface-recordOrchestration"></a>

**`recordOrchestration`** · `packages/agent-factory/src/wave/orchestration-closing.ts:72-83` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestration(params: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<OrchestrationClosing>
```

`orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers
the closing. Throws `invalid` for a blank summary, an entry without a valid audience or an incomplete decision.
