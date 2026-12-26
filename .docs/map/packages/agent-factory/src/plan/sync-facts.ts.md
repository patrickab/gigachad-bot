# `packages/agent-factory/src/plan/sync-facts.ts`

Tells branch and worktree syncs what only plan and wave records know: open plan branches, landings, conflict tasks.

The code that keeps central branches (the branches of plans, waves and workspaces) and coders' worktrees up to date may not read plans or waves itself. This file hands it that knowledge, for the detached run after a target moved and for the syncs of tasks and workspaces.

Consumes:
- The wave records, plan states and brainstorm specifications of the repository
- For the open plan branches, a listing of the repository's waves that the sync run hands in

Provides:
- Which commits a wave's merge or a plan's landing produced, in the form the target gate and a landing's proof take
- The specifications that waves merged in a commit range served, one line each
- Whether a wave's task resolves a conflict of its wave, judged by the key of the wave's conflict records
- The open central branches of plans, as the hooks of a sync run
- A fix wave for a conflict a sync finds between a plan's branch and its target, declared at once and reporting to the plan's session

Invariants:
- The hooks of the plans are made anew for each sync run: they read the listing of waves they are given, so reused ones would sync from old records

Facts:
- A plan is found only through a wave that names its store; for the open branches, not once it landed without a wave declared since
- Whether a plan landed a commit is judged over the repository's waves of any age; the served specifications only over waves open or written to within 24 hours
- A plan store is named after its repository's folder, so a wave of another repository can name it: only a plan of the asked repository counts
- A landing counts only while it is its plan's latest: an earlier landed commit needs another ground to be green
- A conflict in a protected file is only logged by the sync; the plan's landing names it

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](../wave/wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncRecords`](#interface-syncRecords) | constant | ×4 | ×4 |  | `packages/agent-factory/src/plan/sync-facts.ts:24` |
| [`landedCommits`](#interface-landedCommits) | constant | ×3 | ×3 |  | `packages/agent-factory/src/plan/sync-facts.ts:22` |
| [`syncedPlans`](#interface-syncedPlans) | constant | ×1 | ×1 | The hooks of the plans, found through the waves that name them. | `packages/agent-factory/src/plan/sync-facts.ts:27-33` |

<a id="interface-syncRecords"></a>

**`syncRecords`** · `packages/agent-factory/src/plan/sync-facts.ts:24` · constant · ×4 files · ×4 uses

```ts
export const syncRecords: SyncRecords
```

<a id="interface-landedCommits"></a>

**`landedCommits`** · `packages/agent-factory/src/plan/sync-facts.ts:22` · constant · ×3 files · ×3 uses

```ts
export const landedCommits: LandedCommits
```

<a id="interface-syncedPlans"></a>

**`syncedPlans`** · `packages/agent-factory/src/plan/sync-facts.ts:27-33` · constant · ×1 files · ×1 uses

```ts
export const syncedPlans
```

The hooks of the plans, found through the waves that name them.
