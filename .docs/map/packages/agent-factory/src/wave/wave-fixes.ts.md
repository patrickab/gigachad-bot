# `packages/agent-factory/src/wave/wave-fixes.ts`

The fix tasks the factory adds itself: a wave's conflict tasks and the reviewer's `fix:` tasks. The fix of a plan's…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commitSubjects`](#interface-commitSubjects) | function | ×2 | ×3 | The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`. | `packages/agent-factory/src/wave/wave-fixes.ts:106-111` |
| [`undoConflictBranch`](#interface-undoConflictBranch) | function | ×2 | ×2 | The latest conflict's task was cancelled or removed while the wave's branch sits on the target's tip `conflictBranch`… | `packages/agent-factory/src/wave/wave-fixes.ts:78-92` |
| [`REVIEWER_FIX_CAP`](#interface-REVIEWER_FIX_CAP) | constant | ×1 | ×1 | How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`. | `packages/agent-factory/src/wave/wave-fixes.ts:114` |
| [`conflictBranch`](#interface-conflictBranch) | function | ×1 | ×1 | Puts the wave's branch on the target's tip the conflict recorded (from the tip it recorded; there already: nothing), so… | `packages/agent-factory/src/wave/wave-fixes.ts:63-70` |
| [`conflictTask`](#interface-conflictTask) | function | ×1 | ×1 | The events that send a wave whose rebase onto its target conflicted back to building: a `conflict` event (the branch's… | `packages/agent-factory/src/wave/wave-fixes.ts:23-57` |
| [`markersCommit`](#interface-markersCommit) | function | ×1 | ×1 | The commit a conflict task's branch starts on: the wave's change (`head`) merged onto the target's tip `onto` with the… | `packages/agent-factory/src/wave/wave-fixes.ts:98-103` |
| [`reviewerFixEvents`](#interface-reviewerFixEvents) | function | ×1 | ×1 | The events of a fit pass's `fix:` task: a pending task `fix-&lt;n>` titled `fix: ...` (a `tasks` event `by: "reviewer"`);… | `packages/agent-factory/src/wave/wave-fixes.ts:120-130` |

<a id="interface-commitSubjects"></a>

**`commitSubjects`** · `packages/agent-factory/src/wave/wave-fixes.ts:106-111` · function · ×2 files · ×3 uses

```ts
export async function commitSubjects(repo: string, base: string, tip: string, files: readonly string[]): Promise<string>
```

The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`.

<a id="interface-undoConflictBranch"></a>

**`undoConflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:78-92` · function · ×2 files · ×2 uses

```ts
export async function undoConflictBranch(fold: WaveFold, states: TaskStates): Promise<string | null>
```

The latest conflict's task was cancelled or removed while the wave's branch sits on the target's tip `conflictBranch`
moved it to: the branch goes back to the tip the conflict recorded (`update-ref` from that tip only), so no review
sees an empty diff and records `merged` without the wave's change. The detail of the block, or null when nothing
is to undo.

<a id="interface-REVIEWER_FIX_CAP"></a>

**`REVIEWER_FIX_CAP`** · `packages/agent-factory/src/wave/wave-fixes.ts:114` · constant · ×1 files · ×1 uses

```ts
export const REVIEWER_FIX_CAP
```

How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`.

<a id="interface-conflictBranch"></a>

**`conflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:63-70` · function · ×1 files · ×1 uses

```ts
export async function conflictBranch(fold: WaveFold, conflict: WaveConflict): Promise<void>
```

Puts the wave's branch on the target's tip the conflict recorded (from the tip it recorded; there already: nothing),
so its conflict task's commit lands on it. Any other tip, or the branch checked out somewhere: `failed`.

<a id="interface-conflictTask"></a>

**`conflictTask`** · `packages/agent-factory/src/wave/wave-fixes.ts:23-57` · function · ×1 files · ×1 uses

```ts
export async function conflictTask(fold: WaveFold, phase: "review" | "merge", rebaseFiles: readonly string[]): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The events that send a wave whose rebase onto its target conflicted back to building: a
`conflict` event (the branch's tip `head`, the target's tip `onto`, the conflicting files of their merge, else
`rebaseFiles`) and the task `conflict-<n>` that resolves it, its request naming the files and the subjects of both
sides' commits. Null once the wave had `CONFLICT_TASKS`: the conflict blocks it.

<a id="interface-markersCommit"></a>

**`markersCommit`** · `packages/agent-factory/src/wave/wave-fixes.ts:98-103` · function · ×1 files · ×1 uses

```ts
export async function markersCommit(fold: WaveFold, conflict: WaveConflict): Promise<string>
```

The commit a conflict task's branch starts on: the wave's change (`head`) merged onto the target's tip `onto` with the
conflict markers left, one parent `onto`. Made in the repository, so no folder is needed.

<a id="interface-reviewerFixEvents"></a>

**`reviewerFixEvents`** · `packages/agent-factory/src/wave/wave-fixes.ts:120-130` · function · ×1 files · ×1 uses

```ts
export function reviewerFixEvents(fold: WaveFold, fix: { title: string; request: string; model?: Tier }): { key: string; events: NewWaveEvent[] } | null
```

The events of a fit pass's `fix:` task: a pending task `fix-<n>` titled `fix: ...` (a `tasks` event
`by: "reviewer"`); null once the wave has its `REVIEWER_FIX_CAP` of them. `fold` is the wave under its log lock.
