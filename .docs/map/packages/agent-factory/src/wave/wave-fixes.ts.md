# `packages/agent-factory/src/wave/wave-fixes.ts`

Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings

When a wave (a group of coding tasks sharing one branch) conflicts with its target, or its final review rejects it, the wave goes back to building with one more task instead of stopping. For a conflict this file also moves the wave's branch so the repair can land on it, and moves it back when the repair is cancelled.

Consumes:
- The wave's branch and target tips in git, and their merge computed without a worktree
- The wave's log fold: earlier conflicts, fix count and existing task keys
- The protected paths in the target tip's factory.yaml

Provides:
- The events that add a conflict task or a reviewer fix task, or nothing once the wave's limit is used up
- The branch move for a conflict task and its undo
- The starting commit of a conflict task: the wave's change on the target's tip with conflict markers left in
- The refusal of a conflict task, naming the files, when the wave's change touches a file the target protects

Invariants:
- A branch is moved only from the exact tip the conflict recorded: the move for the task fails on any other tip but the target tip it moves to, the undo leaves any other tip as it is
- A branch checked out in a worktree is never moved
- After a cancelled conflict task the branch must return to the wave's own commits: otherwise a review sees an empty diff and records a merge without the change
- The starting commit never holds factory.yaml with markers: in conflict it is the target's version whole, so the wave's side cannot loosen the task's gates

Facts:
- The conflict and the starting commit must be computed from the merge base the review and merge use: that commit sits on the target alone, so a predecessor's leftovers in it would land as the wave's own change
- A file one side deleted carries no conflict markers, so the task's request lists those files separately
- Reviewer fix tasks are capped at 3 per wave and run on the small model tier unless one is given; the conflict cap lives with the task states
- wave-cancel.ts matches the words "checked out" in the undo's text to detect a failure
- No marker shows a conflict in factory.yaml, so the task's request names the commits where the wave's and the merge base's versions are read
- A protection only the wave itself adds does not stop its conflict task: the target's rules count
- Rendered map files the globs do not match are no reason to refuse a conflict task

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`undoConflictBranch`](#interface-undoConflictBranch) | function | ×2 | ×2 | `restoreConflictBranch` for a wave that rests afterwards: the detail of its block, null when nothing was to undo. | `packages/agent-factory/src/wave/wave-fixes.ts:127-129` |
| [`ProtectedConflictError`](#interface-ProtectedConflictError) | class | ×1 | ×1 | A wave's conflict no agent may resolve: its change touches files the target protects. The message says what to do by… | `packages/agent-factory/src/wave/wave-fixes.ts:21` |
| [`REVIEWER_FIX_CAP`](#interface-REVIEWER_FIX_CAP) | constant | ×1 | ×1 | How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`. | `packages/agent-factory/src/wave/wave-fixes.ts:144` |
| [`configConflictText`](#interface-configConflictText) | function | ×1 | ×2 | What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where… | `packages/agent-factory/src/wave/wave-fixes.ts:27-35` |
| [`conflictBranch`](#interface-conflictBranch) | function | ×1 | ×1 | Puts the wave's central branch on the target's tip the conflict recorded (from the tip it recorded; there already:… | `packages/agent-factory/src/wave/wave-fixes.ts:95-102` |
| [`conflictTask`](#interface-conflictTask) | function | ×1 | ×1 | The events that send a wave back to building when bringing its target in (`integrateTarget`) conflicted: a `conflict`… | `packages/agent-factory/src/wave/wave-fixes.ts:44-89` |
| [`markersCommit`](#interface-markersCommit) | function | ×1 | ×1 | The commit a conflict task's branch starts on: the wave's change (`head`) merged onto the target's tip `onto` with the… | `packages/agent-factory/src/wave/wave-fixes.ts:135-141` |
| [`restoreConflictBranch`](#interface-restoreConflictBranch) | function | ×1 | ×1 | The latest conflict's task was cancelled or removed while the wave's central branch sits on the target's tip… | `packages/agent-factory/src/wave/wave-fixes.ts:110-124` |
| [`reviewerFixEvents`](#interface-reviewerFixEvents) | function | ×1 | ×1 | The events of a fit pass's `fix:` task: a pending task `fix-&lt;n>` titled `fix: ...` (a `tasks` event `by: "reviewer"`);… | `packages/agent-factory/src/wave/wave-fixes.ts:150-160` |

<a id="interface-undoConflictBranch"></a>

**`undoConflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:127-129` · function · ×2 files · ×2 uses

```ts
export async function undoConflictBranch(fold: WaveFold, states: TaskStates): Promise<string | null>
```

`restoreConflictBranch` for a wave that rests afterwards: the detail of its block, null when nothing was to undo.

<a id="interface-ProtectedConflictError"></a>

**`ProtectedConflictError`** · `packages/agent-factory/src/wave/wave-fixes.ts:21` · class · ×1 files · ×1 uses

```ts
export class ProtectedConflictError extends Error
```

A wave's conflict no agent may resolve: its change touches files the target protects. The message says what to do by hand.

<a id="interface-REVIEWER_FIX_CAP"></a>

**`REVIEWER_FIX_CAP`** · `packages/agent-factory/src/wave/wave-fixes.ts:144` · constant · ×1 files · ×1 uses

```ts
export const REVIEWER_FIX_CAP
```

How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`.

<a id="interface-configConflictText"></a>

**`configConflictText`** · `packages/agent-factory/src/wave/wave-fixes.ts:27-35` · function · ×1 files · ×2 uses

```ts
export async function configConflictText(repo: string, { kept, other, mergeBase }: { kept: ConfigSide; other: ConfigSide; mergeBase: string }): Promise<string>
```

What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where the others are.

<a id="interface-conflictBranch"></a>

**`conflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:95-102` · function · ×1 files · ×1 uses

```ts
export async function conflictBranch(fold: WaveFold, conflict: WaveConflict): Promise<void>
```

Puts the wave's central branch on the target's tip the conflict recorded (from the tip it recorded; there already: nothing),
so its conflict task's commit lands on it. Any other tip, or the branch checked out somewhere: `failed`.

<a id="interface-conflictTask"></a>

**`conflictTask`** · `packages/agent-factory/src/wave/wave-fixes.ts:44-89` · function · ×1 files · ×1 uses

```ts
export async function conflictTask(fold: WaveFold, phase: "review" | "merge", rebaseFiles: readonly string[]): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The events that send a wave back to building when bringing its target in (`integrateTarget`) conflicted: a
`conflict` event (the central branch's tip `head`, the target's tip `onto`, the conflicting files of their merge, else
`rebaseFiles`) and the task `conflict-<n>` that resolves it, its request naming the files and the subjects of both
sides' commits. Null once the wave had `CONFLICT_TASKS`: the conflict blocks it. Throws `ProtectedConflictError` when
the wave's change touches a file the target's tip protects.

<a id="interface-markersCommit"></a>

**`markersCommit`** · `packages/agent-factory/src/wave/wave-fixes.ts:135-141` · function · ×1 files · ×1 uses

```ts
export async function markersCommit(fold: WaveFold, conflict: WaveConflict): Promise<string>
```

The commit a conflict task's branch starts on: the wave's change (`head`) merged onto the target's tip `onto` with the
conflict markers left (`factory.yaml` in conflict: `onto`'s version whole), one parent `onto`. Made in the repository, so no folder is needed.

<a id="interface-restoreConflictBranch"></a>

**`restoreConflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:110-124` · function · ×1 files · ×1 uses

```ts
export async function restoreConflictBranch(fold: WaveFold, states: TaskStates): Promise<{ isBack: boolean; detail: string } | null>
```

The latest conflict's task was cancelled or removed while the wave's central branch sits on the target's tip `conflictBranch`
moved it to: the central branch goes back to the tip the conflict recorded (`update-ref` from that tip only), so no review
sees an empty diff and records `merged` without the wave's change. Null when nothing is to undo, else whether the
branch is back (not while a worktree has it checked out) and the detail that says so.

<a id="interface-reviewerFixEvents"></a>

**`reviewerFixEvents`** · `packages/agent-factory/src/wave/wave-fixes.ts:150-160` · function · ×1 files · ×1 uses

```ts
export function reviewerFixEvents(fold: WaveFold, fix: { title: string; request: string; model?: Tier }): { key: string; events: NewWaveEvent[] } | null
```

The events of a fit pass's `fix:` task: a pending task `fix-<n>` titled `fix: ...` (a `tasks` event
`by: "reviewer"`); null once the wave has its `REVIEWER_FIX_CAP` of them. `fold` is the wave under its log lock.
