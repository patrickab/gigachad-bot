# `packages/agent-factory/src/pool/pi-slots-folder.ts`

Creates, resets and removes the reusable git worktrees agents work in, with or without installed dependencies.

Each agent gets a folder that must look like a fresh checkout but be ready quickly. This file turns a new or used worktree into exactly the wanted branch or commit with links to other repositories it depends on. A coder's folder also gets a Python environment and package installs cloned from the main checkout; a folder that is only read stays bare.

Consumes:
- The main checkout: its `.venv`, `node_modules` directories, submodule files and git index are read to build the folder
- The host tools agent-venv and agent-subvol; without them the matching step is skipped
- `.git/packages.lock` of the main checkout, which installs there hold exclusively by convention; with that file also `flock`, and bun or npm for the lockfiles found
- The repository's `hooks.after_create` from factory.yaml
- Git's English refusal text for an existing `index.lock`: only that error is tried again
- bun's English `lockfile is frozen` text, which adds the repair advice to a failed install
- npm's English `up to date` answer: without it no clone is remembered as complete, and every new clone runs npm

Provides:
- A folder at exactly the checkout, whether new or reused; a failed step is named in the error
- With `.git/packages.lock` in the main checkout: bun and npm packages that match the folder's own lockfile, or a failed preparation with the reason
- For a bun install refused because the lockfile would change, the error says to repair package.json and bun.lock on the branch
- A bare variant without `.venv`, `node_modules`, hook or packages record
- A refresh of outdated package installs for a gate run, a preview start or a workspace's sync, which does nothing in a bare folder or one that is no slot

Invariants:
- The caller holds the folder's lease while it is prepared or removed
- Uncommitted changes in a reused or removed folder are discarded: work worth keeping must be saved before
- `.deps/` holds exactly the links of the current lease's dependencies after every prepare
- Steps that run at once (reset, package lookup, overlay `.venv`, package clones) all end before a failure is thrown, so none still writes while the caller removes the folder
- `hooks.after_create` runs only after both the packages and the overlay `.venv` are ready, as it may use the `.venv`
- A package directory leaves the packages record before it is cloned, so a failed clone, install or hook is done anew next time
- Locked installs run after all clones: an install in a workspace root also writes its members' `node_modules`
- A clone skips npm only on the main checkout's stamp, never on the folder's own: npm may have repaired in that folder what the main checkout still lacks
- An `index.lock` is never deleted, since its owner may be alive; preparing a reused folder waits for it a few seconds per git step, then fails with git's message

State:
- `pi-slot.packages.json` in the worktree's git directory: per package directory the hash of the lockfile its `node_modules` matches; its presence marks a folder as a slot with installed packages
- `pi-slot.npm-stamps.json` in the worktree's git directory: per package directory the state its last npm install left
- `pi-slot.npm-stamps.json` in the main checkout's `.git`: per package directory the state of the last clone in which npm found nothing to do, shared by all folders

Facts:
- The main checkout's `node_modules` may lag behind its lockfile between a merge and its install, so the lockfile's hash proves nothing about a clone; the folder's own install or a stamp npm found complete does
- The npm stamp reads the manifest, the lockfile, npm's own record and the times of `node_modules` and its scope folders, so it does not see a package missing in a nested `node_modules`; that is why only npm's `up to date` marks a clone complete
- The first clone after the main checkout's npm packages changed still runs npm, later ones skip it; bun always runs
- Without `.git/packages.lock`, or for a lockfile other than `bun.lock` and `package-lock.json`, a clone is trusted to match the main checkout's lockfile and the hook to repair a difference
- agent-venv runs with `UV_NO_CONFIG`, as uv would otherwise read `uv.toml` and `pyproject.toml` that the checkout may be writing at that moment
- The old `.venv` is removed at every preparation; a new overlay is made only with agent-venv and an executable Python in the main checkout's `.venv`
- A preparation looks at every package directory for its install, also those whose record matches; a refresh at the cloned ones only
- A clone waits up to four minutes for an install in the main checkout, then fails
- Resetting a bare folder deletes a `node_modules` or `.venv` an agent left there; resetting a coder's folder keeps `node_modules` for the lockfile comparison
- Submodule files are copied only into a new folder; a reset leaves them as they are
- A reset spares the initialised submodules, nested ones too, read from the main checkout's index: `git submodule` is a shell script of about eight processes
- The after-create hook runs after any clone, when a package directory was dropped, when only the hook can bring one to its lockfile, and in a new folder where nothing was cloned
- The hook must repair relative `link:` symlinks, which break when a snapshot was cloned from another directory depth, where no locked install does
- When the main checkout no longer has a `node_modules` in a package directory, the next prepare or refresh removes the slot's as well, if agent-subvol is installed
- Only the top of the worktree is refreshed: a directory inside it shares the git directory and is left as it is, without an error
- A `node_modules` is searched only down to 4 levels below the main checkout, so a package directory more than 3 levels deep is not found
- A folder that is gone while git still notes its worktree is created anew: the note is removed before `git worktree add`, which would refuse it

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](reading-folders.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SlotDependencies`](#interface-SlotDependencies) | type | ×6 | ×9 | The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name). | `packages/agent-factory/src/pool/pi-slots-folder.ts:44` |
| [`refreshSlotPackages`](#interface-refreshSlotPackages) | function | ×3 | ×5 | Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the… | `packages/agent-factory/src/pool/pi-slots-folder.ts:133-141` |
| [`SlotCheckout`](#interface-SlotCheckout) | type | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:42` |
| [`isRegisteredWorktree`](#interface-isRegisteredWorktree) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:193-198` |
| [`prepareBareFolder`](#interface-prepareBareFolder) | function | ×1 | ×1 | `prepareSlotFolder` for a folder that is only read: the checkout and the dependency links, nothing installed. | `packages/agent-factory/src/pool/pi-slots-folder.ts:105-109` |
| [`prepareSlotFolder`](#interface-prepareSlotFolder) | function | ×1 | ×2 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:90-102` |
| [`removeSlotFolder`](#interface-removeSlotFolder) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:143-149` |

<a id="interface-SlotDependencies"></a>

**`SlotDependencies`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:44` · type · ×6 files · ×9 uses

```ts
export type SlotDependencies
```

The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name).

<a id="interface-refreshSlotPackages"></a>

**`refreshSlotPackages`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:133-141` · function · ×3 files · ×5 uses

```ts
export async function refreshSlotPackages(dir: string): Promise<string[]>
```

Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the package directories reinstalled (relative, "." the root).

<a id="interface-SlotCheckout"></a>

**`SlotCheckout`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:42` · type · ×1 files · ×1 uses

```ts
export type SlotCheckout
```

<a id="interface-isRegisteredWorktree"></a>

**`isRegisteredWorktree`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:193-198` · function · ×1 files · ×1 uses

```ts
export async function isRegisteredWorktree(repo: string, dir: string): Promise<boolean>
```

<a id="interface-prepareBareFolder"></a>

**`prepareBareFolder`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:105-109` · function · ×1 files · ×1 uses

```ts
export async function prepareBareFolder(repo: string, dir: string, checkout: SlotCheckout, dependencies?: SlotDependencies): Promise<void>
```

`prepareSlotFolder` for a folder that is only read: the checkout and the dependency links, nothing installed.

<a id="interface-prepareSlotFolder"></a>

**`prepareSlotFolder`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:90-102` · function · ×1 files · ×2 uses

```ts
export async function prepareSlotFolder(repo: string, dir: string, checkout: SlotCheckout, dependencies?: SlotDependencies): Promise<void>
```

<a id="interface-removeSlotFolder"></a>

**`removeSlotFolder`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:143-149` · function · ×1 files · ×1 uses

```ts
export async function removeSlotFolder(repo: string, dir: string): Promise<void>
```
