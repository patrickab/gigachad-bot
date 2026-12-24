# `packages/agent-factory/src/plan/sync-facts.ts`

Decides whether a new target commit is safe to merge into running work, which files matter to it, and what to tell it.

While agents build on their branches, the branch they started from moves on. Without a model, this file works out whether that new commit passed its checks, which of its changes touch an agent's work, and the message the agent reads. The syncs of target branches, tasks and workspaces act on these facts.

Consumes:
- Recorded landings and gate proofs (recorded runs of a repository's checks)
- repo-map's import graph at a commit or in the working tree
- The wave records and brainstorm specifications behind merged commits

Provides:
- A commit's gate state: green, pending or failing
- The changed files that matter to a set of touched files; none means unaffected
- A sync message with conflicts first, then the served specifications, files, commits and diffs

Invariants:
- A commit whose proof failed is not proven again here and reads failing until a proof started elsewhere runs or passes
- A commit that a plan landed or a wave merged is green without a new proof, because its merge ran the gates

Facts:
- Asking for the gate can start a proof; the variant for recorded facts starts nothing and answers null when only a proof can tell
- Only direct imports count: a change two imports away is not reported
- A landing counts only while it is its plan's latest: an earlier landed commit needs another ground to be green
- Diffs are cut at a line limit over all files; what is cut is named with the `git diff` command that shows it

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](target-sync.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`affectedFiles`](#interface-affectedFiles) | function | ×2 | ×3 | The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file… | `packages/agent-factory/src/plan/sync-facts.ts:81-88` |
| [`changedFiles`](#interface-changedFiles) | function | ×2 | ×3 | Files `from..to` changes, sorted. | `packages/agent-factory/src/plan/sync-facts.ts:68-70` |
| [`syncMessage`](#interface-syncMessage) | function | ×2 | ×2 | The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged in… | `packages/agent-factory/src/plan/sync-facts.ts:103-115` |
| [`targetGate`](#interface-targetGate) | function | ×2 | ×2 | Whether `commit` of `target` may be synced. A commit no plan landed is proven (`baseProof`, which skips a wave's merge… | `packages/agent-factory/src/plan/sync-facts.ts:33-38` |
| [`recordedTargetGate`](#interface-recordedTargetGate) | function | ×1 | ×1 | `targetGate` from what is recorded, starting nothing; null when only a new proof can tell. | `packages/agent-factory/src/plan/sync-facts.ts:41-49` |
| [`touchedFiles`](#interface-touchedFiles) | function | ×1 | ×1 | Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. | `packages/agent-factory/src/plan/sync-facts.ts:73-75` |
| [`SYNC_DIFF_LINES`](#interface-SYNC_DIFF_LINES) | constant | ×0 | ×0 | Lines of diff one sync message shows at most, over all its files. | `packages/agent-factory/src/plan/sync-facts.ts:26` |
| [`SyncMessageInput`](#interface-SyncMessageInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/plan/sync-facts.ts:90-96` |
| [`TargetGate`](#interface-TargetGate) | type | ×0 | ×0 |  | `packages/agent-factory/src/plan/sync-facts.ts:21` |

<a id="interface-affectedFiles"></a>

**`affectedFiles`** · `packages/agent-factory/src/plan/sync-facts.ts:81-88` · function · ×2 files · ×3 uses

```ts
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]>
```

The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.

<a id="interface-changedFiles"></a>

**`changedFiles`** · `packages/agent-factory/src/plan/sync-facts.ts:68-70` · function · ×2 files · ×3 uses

```ts
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]>
```

Files `from..to` changes, sorted.

<a id="interface-syncMessage"></a>

**`syncMessage`** · `packages/agent-factory/src/plan/sync-facts.ts:103-115` · function · ×2 files · ×2 uses

```ts
export async function syncMessage({ cwd, from, to, files, conflicts }: SyncMessageInput): Promise<string>
```

The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.

<a id="interface-targetGate"></a>

**`targetGate`** · `packages/agent-factory/src/plan/sync-facts.ts:33-38` · function · ×2 files · ×2 uses

```ts
export async function targetGate(repo: string, target: string, commit: string, fallbackOrigin: string | null, env: RunnerEnv): Promise<TargetGate>
```

Whether `commit` of `target` may be synced. A commit no plan landed is proven (`baseProof`, which skips a wave's merge commit; a
passed, flaky or running proof reused) with `fallbackOrigin` told of its end: every commit the factory authored is
green already, so the author of an unproven commit is outside it.

<a id="interface-recordedTargetGate"></a>

**`recordedTargetGate`** · `packages/agent-factory/src/plan/sync-facts.ts:41-49` · function · ×1 files · ×1 uses

```ts
export async function recordedTargetGate(repo: string, commit: string): Promise<TargetGate | null>
```

`targetGate` from what is recorded, starting nothing; null when only a new proof can tell.

<a id="interface-touchedFiles"></a>

**`touchedFiles`** · `packages/agent-factory/src/plan/sync-facts.ts:73-75` · function · ×1 files · ×1 uses

```ts
export async function touchedFiles(root: string, base: string): Promise<string[]>
```

Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted.

<a id="interface-SYNC_DIFF_LINES"></a>

**`SYNC_DIFF_LINES`** · `packages/agent-factory/src/plan/sync-facts.ts:26` · constant · ×0 files · ×0 uses

```ts
export const SYNC_DIFF_LINES
```

Lines of diff one sync message shows at most, over all its files.

<a id="interface-SyncMessageInput"></a>

**`SyncMessageInput`** · `packages/agent-factory/src/plan/sync-facts.ts:90-96` · interface · ×0 files · ×0 uses

```ts
export interface SyncMessageInput
```

<a id="interface-TargetGate"></a>

**`TargetGate`** · `packages/agent-factory/src/plan/sync-facts.ts:21` · type · ×0 files · ×0 uses

```ts
export type TargetGate
```
