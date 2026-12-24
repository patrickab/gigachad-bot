# `packages/agent-factory/src/task/worktree-sync.ts`

Merges a moved target branch into a running coder's worktree and refuses its file tools' writes outside that worktree.

Other work lands while a coder is busy, and a coder on an old base meets the conflicts only at its merge. Between its turns or runs, both coder hosts call the sync here, which brings the target's new commit in and keeps uncommitted work. The coder is told only when it has to act or read something.

Consumes:
- The target gate: whether the tip of the target is green, asked only outside a wave
- Which commits landings produced and which files the coder's work is affected by, handed in because this tier may not import the plan area

Provides:
- The text the coder must read about a sync, or nothing
- The check that refuses file-writing tool calls outside the coder's worktree, for both hosts

Invariants:
- It merges and never rebases, so the task's base becomes the synced commit and its squash holds only its own work
- All or nothing: a failing step restores the working tree and HEAD from before
- The merge commit a sync makes never holds conflict markers; those a sync leaves are in the working tree
- For a coder it runs only at a turn or run boundary, never while a tool runs

Facts:
- When the coder's committed work conflicts with the target, nothing is synced and the task's merge brings that conflict up later
- The index equals HEAD after a sync, so what the coder had staged becomes unstaged
- Outside a wave only a green tip is merged; in a wave the tip of its branch is taken as it is
- In a wave the coder hears only of conflicts; the wave's orchestrator, if it has one, is told of a move that affects a task
- A task on a stack commit is not synced, since a predecessor's landed commit would conflict with the same change in the stack
- A sync is skipped while a git operation is in progress in the worktree
- A failed sync is logged and does not disturb the coder's turn
- The write check follows symlinks and expands `@` and `~` as Pi's tools do; a different expansion would open a gap

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](../pi/workspace-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SYNC_MESSAGE_TYPE`](#interface-SYNC_MESSAGE_TYPE) | constant | ×3 | ×3 | Custom type of the message that tells the coder of a sync of its worktree. | `packages/agent-factory/src/task/worktree-sync.ts:29` |
| [`boundarySync`](#interface-boundarySync) | function | ×2 | ×2 | Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,… | `packages/agent-factory/src/task/worktree-sync.ts:75-82` |
| [`worktreeRefusal`](#interface-worktreeRefusal) | function | ×2 | ×2 | Why the call of `tool` writing `paths` must not run: one lies outside the worktree `cwd`; null when it may. | `packages/agent-factory/src/task/worktree-sync.ts:123-128` |
| [`SyncFacts`](#interface-SyncFacts) | interface | ×1 | ×1 | The plan's sync facts (`plan/sync-facts.ts`), handed in by the caller: this tier may not import them. | `packages/agent-factory/src/task/worktree-sync.ts:32-38` |
| [`WorktreeSync`](#interface-WorktreeSync) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/worktree-sync.ts:40-47` |
| [`syncWorktree`](#interface-syncWorktree) | function | ×1 | ×1 | Merges `commit` into the worktree `root` of `task`; null when HEAD holds it already, conflicts with it or a git… | `packages/agent-factory/src/task/worktree-sync.ts:50-69` |

<a id="interface-SYNC_MESSAGE_TYPE"></a>

**`SYNC_MESSAGE_TYPE`** · `packages/agent-factory/src/task/worktree-sync.ts:29` · constant · ×3 files · ×3 uses

```ts
export const SYNC_MESSAGE_TYPE
```

Custom type of the message that tells the coder of a sync of its worktree.

<a id="interface-boundarySync"></a>

**`boundarySync`** · `packages/agent-factory/src/task/worktree-sync.ts:75-82` · function · ×2 files · ×2 uses

```ts
export async function boundarySync(exec: Exec, cwd: string, task: Pick<Task, "branch" | "mainBranch" | "baseSha">, record: Pick<TaskRecord, "wave" | "repo" | "origin"> | undefined, facts: SyncFacts): Promise<string | null>
```

Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,
null when none. A failure is logged and leaves the coder's turn as it is.

<a id="interface-worktreeRefusal"></a>

**`worktreeRefusal`** · `packages/agent-factory/src/task/worktree-sync.ts:123-128` · function · ×2 files · ×2 uses

```ts
export function worktreeRefusal(tool: string, paths: readonly string[], cwd: string): string | null
```

Why the call of `tool` writing `paths` must not run: one lies outside the worktree `cwd`; null when it may.

<a id="interface-SyncFacts"></a>

**`SyncFacts`** · `packages/agent-factory/src/task/worktree-sync.ts:32-38` · interface · ×1 files · ×1 uses

```ts
export interface SyncFacts
```

The plan's sync facts (`plan/sync-facts.ts`), handed in by the caller: this tier may not import them.

<a id="interface-WorktreeSync"></a>

**`WorktreeSync`** · `packages/agent-factory/src/task/worktree-sync.ts:40-47` · interface · ×1 files · ×1 uses

```ts
export interface WorktreeSync
```

<a id="interface-syncWorktree"></a>

**`syncWorktree`** · `packages/agent-factory/src/task/worktree-sync.ts:50-69` · function · ×1 files · ×1 uses

```ts
export async function syncWorktree(exec: Exec, root: string, task: Pick<Task, "branch" | "mainBranch">, commit: string): Promise<WorktreeSync | null>
```

Merges `commit` into the worktree `root` of `task`; null when HEAD holds it already, conflicts with it or a git operation is in progress.
