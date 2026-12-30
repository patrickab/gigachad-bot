# `packages/agent-factory/src/plan/plan-due.ts`

Starts every approved plan that has not started, resumes what a dead process left and wakes waves that may go on.

A start that was missed or cut off, a wave that may be declared since its upstream in another repository merged, and a queued wave nobody poked have to be caught up with no chat or session open. It runs after a landing, after a change of links between goals or of a plan's missing commit message, at the end of each plan stage of a wave runner and from the backend's regular sweep, and hands each due plan to the plan approval. The same run brings back a plan whose architect turn or landing died with its process.

Consumes:
- The standing of every plan, which alone decides whether a plan is ready or stuck
- The upstreams of queued waves and of goals without a wave (`wave-links.ts`)
- The goals of a queued wave that left its plan (`wave-queue.ts`)
- The plan approval's start, which is idempotent and starts a pending architect
- The architect's log and runner lock of a plan store, to tell a cut-off turn from a failed or living one
- A landing's intent and lock, the wave runners' locks and the gate proofs, to tell a landing that died from one that is worked on
- The specifications a wave serves now (the wave's fold), not those it was declared with
- The once-only notes on a plan (`plan-notes.ts`), among them whether a failed landing or a missing commit message was noted
- Whether the plan record holds a commit message

Provides:
- The due plans of a brainstorm with the waves each start declared or why it failed
- A variant for landings and wave runners that never throws: its failure becomes a tool failure of the factory
- One attention note per plan whose due start was refused and whose goals link to another plan
- A poke of each queued wave whose goals are in its plan and whose links hold its start back no more
- A poke of the last ended wave of a plan with an interrupted landing, or finished and left unlanded, whose runner then lands it

Invariants:
- Notes are looked up and written under one lock, so runs at the same time write each once
- A failed start of one plan never keeps the others from starting, nor does a failed wake
- A started plan is started again here only while it reads running, and either a goal without a wave may get one and its store needs no architect turn, or no wave of it is open and it has no wave and no architect turn, or a store without waves has a cut-off turn, fewer times in a row than allowed, and no architect of the plan lives

State:
- The notes on the waves of the plans linked to are the only record of what the owner was told

Facts:
- A finished plan whose landing failure is only noted on a wave, not recorded in the plan's log, is left alone too: waking it would repeat the note on every sweep. It is recognised by the opening words of that note
- A finished plan whose supervisor was told that it has no commit message is not woken for its landing until the record holds one
- A wave whose runner lives is not poked for an interrupted landing: that runner may be the caller, and the poke would repeat a failure at once
- A sandbox call wakes no wave and no landing and restarts no cut-off architect turn
- A running proof counts by its branch, not its commit: a sync may have moved the branch since
- A note is recognised by its headline, so a later change of the reason does not repeat it; renaming one of the plans does
- A refused start of a plan that links to no plan with a wave is told nowhere: it only reads stuck
- A finished plan whose landing a link holds back reads waiting and is not woken; it reads running, and is woken, once its target holds the upstream
- A due plan starts as the first session its record belongs to, not as the caller's
- A leftover store (no wave, no specification) with a cut-off turn makes a running plan due on every sweep; the approval starts no architect for it

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](plan-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pokeDuePlans`](#interface-pokeDuePlans) | function | ×3 | ×4 | `startDuePlans` for a caller whose own work is done: a failure is recorded as a tool failure of the factory, never… | `packages/agent-factory/src/plan/plan-due.ts:63-69` |
| [`recordFailure`](#interface-recordFailure) | function | ×1 | ×3 | Records a failure nobody waits for as a tool failure of the factory. | `packages/agent-factory/src/plan/plan-due.ts:72-76` |
| [`startDuePlans`](#interface-startDuePlans) | function | ×1 | ×1 | Starts every due plan of `brainstormRepo`'s brainstorm in the current release, each as its own session; none without a… | `packages/agent-factory/src/plan/plan-due.ts:58-60` |
| [`DuePlans`](#interface-DuePlans) | type | ×0 | ×0 | The plans that were due, by `plan_name`: the tags of the waves each start declared, or why it failed. | `packages/agent-factory/src/plan/plan-due.ts:49` |

<a id="interface-pokeDuePlans"></a>

**`pokeDuePlans`** · `packages/agent-factory/src/plan/plan-due.ts:63-69` · function · ×3 files · ×4 uses

```ts
export async function pokeDuePlans(brainstormRepo: string, context: DueContext): Promise<void>
```

`startDuePlans` for a caller whose own work is done: a failure is recorded as a tool failure of the factory, never thrown.

<a id="interface-recordFailure"></a>

**`recordFailure`** · `packages/agent-factory/src/plan/plan-due.ts:72-76` · function · ×1 files · ×3 uses

```ts
export async function recordFailure(action: string, error: unknown): Promise<void>
```

Records a failure nobody waits for as a tool failure of the factory.

<a id="interface-startDuePlans"></a>

**`startDuePlans`** · `packages/agent-factory/src/plan/plan-due.ts:58-60` · function · ×1 files · ×1 uses

```ts
export async function startDuePlans(brainstormRepo: string, context: DueContext): Promise<DuePlans>
```

Starts every due plan of `brainstormRepo`'s brainstorm in the current release, each as its own session; none without a brainstorm.

<a id="interface-DuePlans"></a>

**`DuePlans`** · `packages/agent-factory/src/plan/plan-due.ts:49` · type · ×0 files · ×0 uses

```ts
export type DuePlans
```

The plans that were due, by `plan_name`: the tags of the waves each start declared, or why it failed.
