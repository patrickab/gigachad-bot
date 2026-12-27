# `packages/agent-factory/src/wave/orchestration-closing.ts`

Defines the closing an orchestrator ends its turn with, checks it and stores its decisions.

A wave's orchestrator reports what it built, decided and left open in one structured answer, which the plan's report and later agents read. The wave runner records the thread's typed answer through here.

Consumes:
- The wave's declaration and the plan's memory store

Provides:
- The closing's schema, used as a thread's output schema
- The checks of a closing, and one `decisions` fact in the wave's own contract holding every decision in force
- The decision schema and check the architect's answer shares, without keys

Facts:
- A refused closing stores nothing and leaves the thread's turn unclosed
- A closing states only new, changed and withdrawn decisions by key; one it does not mention still holds, a changed one keeps its place and new ones come last
- A closing is refused when no decision would hold after it, so a first one needs decisions
- All other fields of a closing are stated whole each time
- Further facts under `decisions`, as an earlier release left them, are merged into one and retired
- A closing that changes no decision changes no text, so nobody is told of a contract change, except that the first one over key-less entries stores their keys
- `plan_complete` is required of every closing, as the last one decides whether handoffs with nothing open still wake the orchestrator

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DECISION`](#interface-DECISION) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:21` |
| [`ORCHESTRATION_DONE_PARAMS`](#interface-ORCHESTRATION_DONE_PARAMS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:34-46` |
| [`ORCHESTRATION_DONE_TOOL`](#interface-ORCHESTRATION_DONE_TOOL) | constant | ×1 | ×7 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:16` |
| [`OrchestrationDoneParams`](#interface-OrchestrationDoneParams) | type | ×1 | ×3 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:47` |
| [`decisionEntries`](#interface-decisionEntries) | function | ×1 | ×1 | `tool`'s decisions; throws for none or naming the first incomplete one. | `packages/agent-factory/src/wave/orchestration-closing.ts:76-80` |
| [`recordOrchestration`](#interface-recordOrchestration) | function | ×1 | ×1 | `orchestration_done`'s effect: checks the closing and stores its decisions in the wave's own contract; answers the… | `packages/agent-factory/src/wave/orchestration-closing.ts:121-127` |

<a id="interface-DECISION"></a>

**`DECISION`** · `packages/agent-factory/src/wave/orchestration-closing.ts:21` · constant · ×1 files · ×1 uses

```ts
export const DECISION
```

<a id="interface-ORCHESTRATION_DONE_PARAMS"></a>

**`ORCHESTRATION_DONE_PARAMS`** · `packages/agent-factory/src/wave/orchestration-closing.ts:34-46` · constant · ×1 files · ×2 uses

```ts
export const ORCHESTRATION_DONE_PARAMS
```

<a id="interface-ORCHESTRATION_DONE_TOOL"></a>

**`ORCHESTRATION_DONE_TOOL`** · `packages/agent-factory/src/wave/orchestration-closing.ts:16` · constant · ×1 files · ×7 uses

```ts
export const ORCHESTRATION_DONE_TOOL
```

<a id="interface-OrchestrationDoneParams"></a>

**`OrchestrationDoneParams`** · `packages/agent-factory/src/wave/orchestration-closing.ts:47` · type · ×1 files · ×3 uses

```ts
export type OrchestrationDoneParams
```

<a id="interface-decisionEntries"></a>

**`decisionEntries`** · `packages/agent-factory/src/wave/orchestration-closing.ts:76-80` · function · ×1 files · ×1 uses

```ts
export function decisionEntries(decisions: WaveDecision[], tool: string): WaveDecision[]
```

`tool`'s decisions; throws for none or naming the first incomplete one.

<a id="interface-recordOrchestration"></a>

**`recordOrchestration`** · `packages/agent-factory/src/wave/orchestration-closing.ts:121-127` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestration(params: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<OrchestrationClosing>
```

`orchestration_done`'s effect: checks the closing and stores its decisions in the wave's own contract; answers
the closing. Throws `invalid`, storing nothing, for a blank summary, an entry without a valid audience or decisions
that cannot be applied.
