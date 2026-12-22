# `packages/agent-factory/src/plan/plan-stage.ts`

The wave runner's plan stage: after every final wave the plan's approval (dependents of other repositories may start…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`landFinishedPlan`](#interface-landFinishedPlan) | function | ×1 | ×1 | Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the… | `packages/agent-factory/src/plan/plan-stage.ts:40-90` |
| [`wavePlanDocument`](#interface-wavePlanDocument) | function | ×1 | ×1 | The wave's plan as one document (`plans.get`'s full card text); null for a store without a plan record. | `packages/agent-factory/src/plan/plan-stage.ts:126-134` |

<a id="interface-landFinishedPlan"></a>

**`landFinishedPlan`** · `packages/agent-factory/src/plan/plan-stage.ts:40-90` · function · ×1 files · ×1 uses

```ts
export async function landFinishedPlan(fold: WaveFold, callTool: FactoryToolCall): Promise<boolean>
```

Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the
landing is still decided. The plan lands once every wave of each of its stores is final, one merged, and every
specification of the plan, in every repository, has a merged wave.
Landing: `plans.finish` lands each store not landed yet, in builds-on order, which notes its landing and runs the
approval again. A failure stops the sequence and reaches the supervisor as a note. A landing that waits for its
proof or declared the store's fix wave pauses it without a note: the proof's runner or the fix wave's final stage
pokes the plan stage again, which goes on from that store.
Before the first store lands, each store's open minor findings get one minors wave; the plan lands once they are final.
Once every store has landed, the plan's dependency checkouts are removed.
Answers whether a store's landing waits on uncommitted files of its target's checkout: nothing pokes it, the caller
tries again.

<a id="interface-wavePlanDocument"></a>

**`wavePlanDocument`** · `packages/agent-factory/src/plan/plan-stage.ts:126-134` · function · ×1 files · ×1 uses

```ts
export async function wavePlanDocument(fold: WaveFold, callTool: FactoryToolCall): Promise<string | null>
```

The wave's plan as one document (`plans.get`'s full card text); null for a store without a plan record.
