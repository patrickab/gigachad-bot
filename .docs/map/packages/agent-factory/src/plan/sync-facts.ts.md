# `packages/agent-factory/src/plan/sync-facts.ts`

Tells branch and worktree syncs what only plan and wave records know: open plan branches, landings, conflict tasks.

The code that keeps central branches (the branches of plans, waves and workspaces) up to date takes this knowledge as hooks instead of reading plans itself. A conflict between a plan's branch and its target becomes a fix wave here at once.

Consumes:
- Wave records, plan states and brainstorm specifications
- For the open plan branches, a listing of the repository's waves that the sync run hands in

Provides:
- Which commits a wave's merge or a plan's landing produced, for the target gate and a landing's proof, so they count as green without a proof
- The specifications that waves merged in a commit range served, one line each
- Whether a wave's task resolves a conflict of its wave, judged by the key of the wave's conflict records
- The open central branches of plans as the hooks of a sync run, with a fix wave for a conflict found; nobody is told of a new tip

Invariants:
- The hooks of the plans are made anew for each sync run: they read the wave listing they are given

Facts:
- A plan is found only through a wave that names its store
- Landed and set-aside plans give no open branch
- Only a plan of the asked repository counts, even when a wave of another one names its store
- Of the conflicts handed to `settle` the first one is taken, and the fix wave reports to the plan's session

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
