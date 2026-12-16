# `src/frontend/lib/backend/api/git.ts`

Git worktree and diff routes of mounted file roots.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../domain/files.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchRootDiffFiles`](#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/backend/api/git.ts:31-33` |
| [`createWorktree`](#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/backend/api/git.ts:11-13` |
| [`deleteWorktreeBranch`](#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/backend/api/git.ts:26-28` |
| [`fetchRootDiffContent`](#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/git.ts:40-42` |
| [`fetchRootFileDiff`](#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/backend/api/git.ts:36-38` |
| [`fetchWorktrees`](#interface-fetchWorktrees) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/git.ts:6-8` |
| [`openDefaultWorktree`](#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/backend/api/git.ts:16-18` |
| [`removeWorktree`](#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/backend/api/git.ts:21-23` |

<a id="interface-fetchRootDiffFiles"></a>

**`fetchRootDiffFiles`** · `src/frontend/lib/backend/api/git.ts:31-33` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

<a id="interface-createWorktree"></a>

**`createWorktree`** · `src/frontend/lib/backend/api/git.ts:11-13` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile>
```

Pull `base`, then branch worktree `name` off it, returns the new worktree's path.

<a id="interface-deleteWorktreeBranch"></a>

**`deleteWorktreeBranch`** · `src/frontend/lib/backend/api/git.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void>
```

Throws ApiError 409 when the branch is not fully merged and `force` is off.

<a id="interface-fetchRootDiffContent"></a>

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/git.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

<a id="interface-fetchRootFileDiff"></a>

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/git.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<{ supported: boolean; status?: DiffStatus; patch?: string }>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

<a id="interface-fetchWorktrees"></a>

**`fetchWorktrees`** · `src/frontend/lib/backend/api/git.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function fetchWorktrees(root: string): Promise<WorktreeList>
```

<a id="interface-openDefaultWorktree"></a>

**`openDefaultWorktree`** · `src/frontend/lib/backend/api/git.ts:16-18` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

<a id="interface-removeWorktree"></a>

**`removeWorktree`** · `src/frontend/lib/backend/api/git.ts:21-23` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.
