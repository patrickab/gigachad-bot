# `packages/agent-factory/src/task/worktree-sync.ts`

Decides when a running coder's worktree gets its moved target, and refuses its file tools' writes outside that worktree.

Other work lands while a coder is busy, and a coder on an old base meets the conflicts only at its merge. Between its turns or runs, both coder hosts call the sync here, which has the target's new commit merged in and keeps uncommitted work, or asks the coder to merge a commit that conflicts with its own commits. The coder is told only when it has to act or read something.

Consumes:
- The merge into a checkout and the wording of the affected-sync message (`central-worktree/sync.ts`)
- The target gate: whether the tip of the target is green, asked only outside a wave
- Which commits landings produced, which specifications merged waves served and whether a task resolves a wave's conflict, handed in because this tier may not import the wave or plan areas
- A tool call's raw input: the `path` of `write` and `edit`, the file headers and `MV` targets of `hashline_edit`

Provides:
- The text the coder must read about a sync, or nothing
- For a tip that conflicts with the coder's commits: one notice per tip naming the commit, the files and how to merge it, with HEAD and working tree unchanged
- The check that refuses file-writing tool calls outside the coder's worktree, for both hosts

Invariants:
- For a coder it runs only at a turn or run boundary, never while a tool runs

State:
- The last conflicting tip the coder was told of, with its branch, in `factory-told-conflict` in the worktree's own git dir

Facts:
- The merge command told to the coder sets `GIT_REPLACE_REF_BASE`: the coder's shell lacks it, and a plain `git merge` can report conflicts the factory's merge has not
- No conflict notice in a merge's conflict round, whose message already told the coder, nor on a wave's conflict task
- A task moved to another worktree is told of the same conflicting tip again
- Outside a wave only a green tip is merged or reported as conflicting; in a wave the tip of its branch is taken as it is
- In a wave the coder hears only of conflicts; the wave's orchestrator, if it has one, is told of a move that affects a task
- A task on a stack commit is not synced, since a predecessor's landed commit would conflict with the same change in the stack
- A failed sync is logged and does not disturb the coder's turn
- The write check follows symlinks and expands `@`, `~` and `file://` as Pi's tools do; a different expansion would open a gap
- A tool not named in the path extraction passes the check, so a new file-writing tool must be added there

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](../pi/workspace-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`boundarySync`](#interface-boundarySync) | function | ×2 | ×2 | Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,… | `packages/agent-factory/src/task/worktree-sync.ts:39-46` |
| [`syncDraft`](#interface-syncDraft) | constant | ×2 | ×3 | The message that carries `content`, what the coder must read of a sync. | `packages/agent-factory/src/task/worktree-sync.ts:29` |
| [`worktreeRefusal`](#interface-worktreeRefusal) | function | ×2 | ×2 | Why the call of `tool` with `input` must not run: it writes outside the worktree `cwd`; null when it may. | `packages/agent-factory/src/task/worktree-sync.ts:126-131` |
| [`SYNC_MESSAGE_TYPE`](#interface-SYNC_MESSAGE_TYPE) | constant | ×0 | ×0 | Custom type of the message that tells the coder of a sync of its worktree. | `packages/agent-factory/src/task/worktree-sync.ts:26` |

<a id="interface-boundarySync"></a>

**`boundarySync`** · `packages/agent-factory/src/task/worktree-sync.ts:39-46` · function · ×2 files · ×2 uses

```ts
export async function boundarySync(exec: Exec, cwd: string, task: SyncedTask, record: SyncedRecord | undefined, syncRecords: SyncRecords, isMergeConflictRound = false): Promise<string | null>
```

Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,
null when none. A failure is logged and leaves the coder's turn as it is.
`isMergeConflictRound`: the task's merge already told the coder of its conflict.

<a id="interface-syncDraft"></a>

**`syncDraft`** · `packages/agent-factory/src/task/worktree-sync.ts:29` · constant · ×2 files · ×3 uses

```ts
export const syncDraft
```

The message that carries `content`, what the coder must read of a sync.

<a id="interface-worktreeRefusal"></a>

**`worktreeRefusal`** · `packages/agent-factory/src/task/worktree-sync.ts:126-131` · function · ×2 files · ×2 uses

```ts
export function worktreeRefusal(tool: string, input: unknown, cwd: string): string | null
```

Why the call of `tool` with `input` must not run: it writes outside the worktree `cwd`; null when it may.

<a id="interface-SYNC_MESSAGE_TYPE"></a>

**`SYNC_MESSAGE_TYPE`** · `packages/agent-factory/src/task/worktree-sync.ts:26` · constant · ×0 files · ×0 uses

```ts
export const SYNC_MESSAGE_TYPE
```

Custom type of the message that tells the coder of a sync of its worktree.
