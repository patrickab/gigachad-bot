# `packages/agent-factory/src/wave/orchestration-closing.ts`

Checks the closing an orchestrator hands over after a turn and stores its decisions.

A wave's orchestrator reports what it built, decided and left open in a closing, which the plan's report and later agents read. It hands it over with the `orchestration_done` tool, and the wave's orchestrator turn records an accepted one.

Consumes:
- The `orchestration_done` contract of `agents/contracts`, which defines the closing's schema, the audiences of its entries included
- The wave's declaration and the plan's memory store

Provides:
- The check of a closing while its agent can still correct it, run by the hand-over tool
- The recording of a closing: one `decisions` fact in the wave's own contract holding every decision in force, and the closing with its owner notes
- A refusal (`invalid`), storing nothing, for a blank summary or decisions that cannot be applied
- The check of a list of decisions that the architect's receiver check shares

Facts:
- An entry's audience is not checked here: the contract's schema limits it to `owner` or `internal` when the closing is handed over
- A closing states only new, changed and withdrawn decisions by key; one it does not mention still holds, a changed one keeps its place and new ones come last
- The check refuses withdrawing a key that is not in force; recording ignores it, so applying a closing again changes nothing
- A closing is refused when no decision would hold after it, so a first one needs decisions
- All other fields of a closing are stated whole each time
- Further facts under `decisions`, as an earlier release left them, are merged into one and retired

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ORCHESTRATION_DONE_TOOL`](#interface-ORCHESTRATION_DONE_TOOL) | constant | ×1 | ×3 |  | `packages/agent-factory/src/wave/orchestration-closing.ts:18` |
| [`checkOrchestrationDone`](#interface-checkOrchestrationDone) | constant | ×1 | ×1 | `checkOrchestration` for a hand-over: the wave and its plan are the thread's values. | `packages/agent-factory/src/wave/orchestration-closing.ts:104-106` |
| [`decisionEntries`](#interface-decisionEntries) | function | ×1 | ×1 | `tool`'s decisions; throws for none or naming the first incomplete one. | `packages/agent-factory/src/wave/orchestration-closing.ts:48-52` |
| [`recordOrchestration`](#interface-recordOrchestration) | function | ×1 | ×1 | `orchestration_done`'s effect: stores the closing's decisions in the wave's own contract and answers the closing. | `packages/agent-factory/src/wave/orchestration-closing.ts:109-113` |
| [`checkOrchestration`](#interface-checkOrchestration) | function | ×0 | ×0 | `orchestration_done`'s check: throws `invalid` for a blank summary or decisions that cannot be applied to those in… | `packages/agent-factory/src/wave/orchestration-closing.ts:93-101` |

<a id="interface-ORCHESTRATION_DONE_TOOL"></a>

**`ORCHESTRATION_DONE_TOOL`** · `packages/agent-factory/src/wave/orchestration-closing.ts:18` · constant · ×1 files · ×3 uses

```ts
export const ORCHESTRATION_DONE_TOOL
```

<a id="interface-checkOrchestrationDone"></a>

**`checkOrchestrationDone`** · `packages/agent-factory/src/wave/orchestration-closing.ts:104-106` · constant · ×1 files · ×1 uses

```ts
export const checkOrchestrationDone
```

`checkOrchestration` for a hand-over: the wave and its plan are the thread's values.

<a id="interface-decisionEntries"></a>

**`decisionEntries`** · `packages/agent-factory/src/wave/orchestration-closing.ts:48-52` · function · ×1 files · ×1 uses

```ts
export function decisionEntries(decisions: WaveDecision[], tool: string): WaveDecision[]
```

`tool`'s decisions; throws for none or naming the first incomplete one.

<a id="interface-recordOrchestration"></a>

**`recordOrchestration`** · `packages/agent-factory/src/wave/orchestration-closing.ts:109-113` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestration(params: OrchestrationDone, ids: { wave: string; plan: string }): Promise<OrchestrationClosing>
```

`orchestration_done`'s effect: stores the closing's decisions in the wave's own contract and answers the closing.

<a id="interface-checkOrchestration"></a>

**`checkOrchestration`** · `packages/agent-factory/src/wave/orchestration-closing.ts:93-101` · function · ×0 files · ×0 uses

```ts
export async function checkOrchestration(params: OrchestrationDone, ids: { wave: string; plan: string }): Promise<void>
```

`orchestration_done`'s check: throws `invalid` for a blank summary or decisions
that cannot be applied to those in force, the withdrawal of a key none of them has included. Writes nothing.
