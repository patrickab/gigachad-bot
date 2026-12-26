# `packages/agent-factory/src/pool/borrowed-folder.ts`

Lends agents that only read a work folder with installed dependencies, for one command or one preview.

Reading agents work in bare folders without dependencies, so they could not run a test or start the app there. This lends them a coder's kind of folder (a pi-slot) for the length of one call. It serves the `factory borrow` command and the preview app of a wave's final review.

Consumes:
- The pi-slot pool, leased as a child so that the borrow never queues
- The core budget, in which a borrowed command is booked as an agent's probe
- A callback from the caller that saves the work of a dead coder whose slot the borrow lands on
- The caller's agent values, which say which scout, wave, workspace, plan or planner run it works for

Provides:
- A folder at exactly the given commit, released when the call ends, also after an error
- For a command: the same relative directory and the same `.deps` links as the caller's folder, and the command's exit code
- Whom a calling reading agent works for, as the owner of its borrow; any other caller is refused

Invariants:
- The lease is a child's: a borrower whose parent holds a slot could otherwise wait for that slot

Facts:
- Only the HEAD commit is there: uncommitted changes of the caller's folder are not tested
- The folder is borrowed first and held while the command waits for its cores
- At a full pool with no free slot to evict, the borrowed folder lies above the cap

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)

## Imported by

- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withBorrowedFolder`](#interface-withBorrowedFolder) | function | ×3 | ×3 | Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only. | `packages/agent-factory/src/pool/borrowed-folder.ts:36-48` |
| [`borrowOwner`](#interface-borrowOwner) | function | ×1 | ×1 | Whom the calling reading agent works for, from its agent values; refused for any other caller. | `packages/agent-factory/src/pool/borrowed-folder.ts:22-33` |
| [`runInBorrowedFolder`](#interface-runInBorrowedFolder) | function | ×1 | ×1 | Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative… | `packages/agent-factory/src/pool/borrowed-folder.ts:51-63` |

<a id="interface-withBorrowedFolder"></a>

**`withBorrowedFolder`** · `packages/agent-factory/src/pool/borrowed-folder.ts:36-48` · function · ×3 files · ×3 uses

```ts
export async function withBorrowedFolder<T>(
  input: { repo: string; commit: string; dependencies?: SlotDependencies; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
  run: (folder: string) => Promise<T>,
): Promise<T>
```

Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only.

<a id="interface-borrowOwner"></a>

**`borrowOwner`** · `packages/agent-factory/src/pool/borrowed-folder.ts:22-33` · function · ×1 files · ×1 uses

```ts
export function borrowOwner(): SlotOwner
```

Whom the calling reading agent works for, from its agent values; refused for any other caller.

<a id="interface-runInBorrowedFolder"></a>

**`runInBorrowedFolder`** · `packages/agent-factory/src/pool/borrowed-folder.ts:51-63` · function · ×1 files · ×1 uses

```ts
export async function runInBorrowedFolder(
  argv: string[],
  { cwd, owner, saveDeadHolderWork }: { cwd: string; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
): Promise<number>
```

Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative directory and with the same `.deps` links; its exit code.
