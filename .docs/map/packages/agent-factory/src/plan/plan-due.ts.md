# `packages/agent-factory/src/plan/plan-due.ts`

Starts every approved plan that nothing holds back any more, and tells the owner once about plans that stay behind.

A plan can wait for other plans of the same repository's brainstorm. When one lands, the plans behind it have to start with no chat or session open, and a start that was missed or cut off has to be caught up. It runs after a landing, at the end of each plan stage of a wave runner and from the backend's regular sweep, and hands each due plan to the plan approval. The same run wakes a plan whose landing was interrupted after the target moved.

Consumes:
- The standing of every plan, which alone decides whether a plan is ready or stuck
- The plan approval's start, which is idempotent
- The architect's log of a plan store, to tell a cut-off start from a failed architect
- A landing's intent and lock, to tell an interrupted landing from a running one

Provides:
- The due plans of a brainstorm with the waves each start declared or why it failed
- A variant for landings and wave runners that never throws: its failure becomes a tool failure of the factory
- One attention note per waiting plan and cancelled or stuck plan it waits for, and one per plan with links to other plans whose due start was refused
- A poke of the last ended wave of a plan with an interrupted landing, whose runner then finishes it

Invariants:
- Notes are looked up and written under one lock, so runs at the same time write each once
- A failed start of one plan never keeps the others from starting, nor does a failed wake
- A started plan with any wave or architect turn is never started again here, whatever state it reads

State:
- The notes on the waves of the plan waited for are the only record of what the owner was told

Facts:
- A wave whose runner lives is not poked for an interrupted landing: that runner may be the caller, and the poke would repeat a failure at once
- A sandbox call wakes no interrupted landing
- A note is recognised by its headline, so a later change of the reason does not repeat it; renaming one of the plans does
- A plan whose blocker has no wave, such as a blocker that never started, is told nowhere: it only reads stuck
- A due plan starts as the first session its record belongs to, not as the caller's

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-links.ts`](plan-links.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pokeDuePlans`](#interface-pokeDuePlans) | function | ×2 | ×2 | `startDuePlans` for a caller whose own work is done: a failure is recorded as a tool failure of the factory, never… | `packages/agent-factory/src/plan/plan-due.ts:49-55` |
| [`startDuePlans`](#interface-startDuePlans) | function | ×1 | ×1 | Starts every due plan of `brainstormRepo`'s brainstorm in the current release, each as its own session; none without a… | `packages/agent-factory/src/plan/plan-due.ts:44-46` |
| [`DuePlans`](#interface-DuePlans) | type | ×0 | ×0 | The plans that were due, by `plan_name`: the tags of the waves each start declared, or why it failed. | `packages/agent-factory/src/plan/plan-due.ts:34` |

<a id="interface-pokeDuePlans"></a>

**`pokeDuePlans`** · `packages/agent-factory/src/plan/plan-due.ts:49-55` · function · ×2 files · ×2 uses

```ts
export async function pokeDuePlans(brainstormRepo: string, context: DueContext): Promise<void>
```

`startDuePlans` for a caller whose own work is done: a failure is recorded as a tool failure of the factory, never thrown.

<a id="interface-startDuePlans"></a>

**`startDuePlans`** · `packages/agent-factory/src/plan/plan-due.ts:44-46` · function · ×1 files · ×1 uses

```ts
export async function startDuePlans(brainstormRepo: string, context: DueContext): Promise<DuePlans>
```

Starts every due plan of `brainstormRepo`'s brainstorm in the current release, each as its own session; none without a brainstorm.

<a id="interface-DuePlans"></a>

**`DuePlans`** · `packages/agent-factory/src/plan/plan-due.ts:34` · type · ×0 files · ×0 uses

```ts
export type DuePlans
```

The plans that were due, by `plan_name`: the tags of the waves each start declared, or why it failed.
