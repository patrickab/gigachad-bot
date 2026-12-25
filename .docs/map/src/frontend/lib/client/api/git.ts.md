# `src/frontend/lib/client/api/git.ts`

Backend calls for git worktrees and uncommitted changes of mounted folders.

Consumes:
- The worktree and diff routes under `/api/fileroots`

Provides:
- Listing, creating and removing worktrees and their branches
- The files that differ from HEAD, and one file's patch or both contents

Facts:
- A listing has change counts only for the worktrees the sidebar shows; the selected one gets them only when the call names it
- Removing a worktree with uncommitted changes, or a branch not fully merged, is rejected with 409 unless forced
- Creating a worktree pulls its base branch first when the clone has an `origin`; opening the default branch neither pulls nor switches the main checkout
- Binary and oversized files have no patch and are answered with `supported` false
- Line counts are null for a file without a text diff, and for all files when the caller asks for none

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../domain/files.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchRootDiffFiles`](#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/client/api/git.ts:35-39` |
| [`createWorktree`](#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/client/api/git.ts:12-14` |
| [`deleteWorktreeBranch`](#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/client/api/git.ts:29-32` |
| [`fetchRootDiffContent`](#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/git.ts:46-48` |
| [`fetchRootFileDiff`](#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/client/api/git.ts:42-44` |
| [`fetchWorktrees`](#interface-fetchWorktrees) | function | ×1 | ×1 | The clone's worktrees, with counts for those the sidebar shows; `checkout` names the selected one. | `src/frontend/lib/client/api/git.ts:7-9` |
| [`openDefaultWorktree`](#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/client/api/git.ts:17-19` |
| [`removeWorktree`](#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/client/api/git.ts:24-26` |

<a id="interface-fetchRootDiffFiles"></a>

**`fetchRootDiffFiles`** · `src/frontend/lib/client/api/git.ts:35-39` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

<a id="interface-createWorktree"></a>

**`createWorktree`** · `src/frontend/lib/client/api/git.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile>
```

Pull `base`, then branch worktree `name` off it, returns the new worktree's path.

<a id="interface-deleteWorktreeBranch"></a>

**`deleteWorktreeBranch`** · `src/frontend/lib/client/api/git.ts:29-32` · function · ×1 files · ×1 uses

```ts
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void>
```

Throws ApiError 409 when the branch is not fully merged and `force` is off.

<a id="interface-fetchRootDiffContent"></a>

**`fetchRootDiffContent`** · `src/frontend/lib/client/api/git.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

<a id="interface-fetchRootFileDiff"></a>

**`fetchRootFileDiff`** · `src/frontend/lib/client/api/git.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<components["schemas"]["FileDiffResponse"]>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

<a id="interface-fetchWorktrees"></a>

**`fetchWorktrees`** · `src/frontend/lib/client/api/git.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function fetchWorktrees(root: string, checkout?: string): Promise<WorktreeList>
```

The clone's worktrees, with counts for those the sidebar shows; `checkout` names the selected one.

<a id="interface-openDefaultWorktree"></a>

**`openDefaultWorktree`** · `src/frontend/lib/client/api/git.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

<a id="interface-removeWorktree"></a>

**`removeWorktree`** · `src/frontend/lib/client/api/git.ts:24-26` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.
