# `packages/agent-factory/src/pool/borrowed-folder.ts`

A prepared folder (dependencies installed as for a coder) borrowed for one call, for the reading roles, whose own…

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)

## Imported by

- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runInBorrowedFolder`](#interface-runInBorrowedFolder) | function | ×1 | ×1 | Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative… | `packages/agent-factory/src/pool/borrowed-folder.ts:34-46` |
| [`withBorrowedFolder`](#interface-withBorrowedFolder) | function | ×1 | ×1 | Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only. | `packages/agent-factory/src/pool/borrowed-folder.ts:19-31` |

<a id="interface-runInBorrowedFolder"></a>

**`runInBorrowedFolder`** · `packages/agent-factory/src/pool/borrowed-folder.ts:34-46` · function · ×1 files · ×1 uses

```ts
export async function runInBorrowedFolder(
  argv: string[],
  { cwd, owner, saveDeadHolderWork }: { cwd: string; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
): Promise<number>
```

Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative directory and with the same `.deps` links; its exit code.

<a id="interface-withBorrowedFolder"></a>

**`withBorrowedFolder`** · `packages/agent-factory/src/pool/borrowed-folder.ts:19-31` · function · ×1 files · ×1 uses

```ts
export async function withBorrowedFolder<T>(
  input: { repo: string; commit: string; dependencies?: SlotDependencies; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
  run: (folder: string) => Promise<T>,
): Promise<T>
```

Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only.
