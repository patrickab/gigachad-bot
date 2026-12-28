# `packages/harness-bridge/src/places/projectFile.ts`

Finds the project's agent settings file for a folder and reads it as committed on the default branch.

A repository can carry agent settings in `.agents/place.md`. They are read from git and not from the working tree, so uncommitted or other-branch edits of that file never affect a thread. Resolving a thread's place uses it for the project layer and for role files that layer picks.

Consumes:
- The `git` command, run in the repository that holds the folder

Provides:
- The nearest committed place file from a folder up to the repository root, with its commit
- Any file's text as committed at a given commit
- The rule harness-bridge and the agent factory use for a repository's default branch: the branch `origin/HEAD` names, else `main`, else `master`

Invariants:
- The nearest folder is decided on the commit's tree, never on the working tree
- The local default branch is preferred over its `origin` counterpart
- Nothing is written and nothing is parsed here

Facts:
- Git runs with `LC_ALL=C` because "not in a checkout" and a broken ref are recognised by the text of git's messages
- Git answers a damaged ref with the same exit code as an absent one; only its warning tells them apart
- A ref is looked up without `^{commit}`, because peeling answers a missing commit object like an absent ref; reading the tree then fails as `unreadable`
- Repository-location variables such as `GIT_DIR` are removed from git's environment, otherwise it would read another repository
- No repository, no default branch or no file answers null; any other failure git reports throws `unreadable`
- In a linked worktree the answered path is the worktree's own, though the content comes from the shared default branch

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readCommittedFile`](#interface-readCommittedFile) | function | ×2 | ×1 | null when the file is not in `commit`. | `packages/harness-bridge/src/places/projectFile.ts:54-63` |
| [`CommittedFile`](#interface-CommittedFile) | type | ×1 | ×2 |  | `packages/harness-bridge/src/places/projectFile.ts:6-14` |
| [`defaultBranch`](#interface-defaultBranch) | function | ×1 | ×0 | The branch `origin/HEAD` names, else `main`, else `master`; its commit is the local one, else that of `origin`. | `packages/harness-bridge/src/places/projectFile.ts:80-89` |
| [`findProjectPlaceFile`](#interface-findProjectPlaceFile) | function | ×1 | ×1 | The nearest `.agents/place.md` from `cwd` up to the repository's root as committed on the default branch; null when… | `packages/harness-bridge/src/places/projectFile.ts:34-51` |

<a id="interface-readCommittedFile"></a>

**`readCommittedFile`** · `packages/harness-bridge/src/places/projectFile.ts:54-63` · function · ×2 files · ×1 uses

```ts
export async function readCommittedFile(repoRoot: string, commit: string, absolutePath: string): Promise<string | null>
```

null when the file is not in `commit`.

<a id="interface-CommittedFile"></a>

**`CommittedFile`** · `packages/harness-bridge/src/places/projectFile.ts:6-14` · type · ×1 files · ×2 uses

```ts
export type CommittedFile
```

<a id="interface-defaultBranch"></a>

**`defaultBranch`** · `packages/harness-bridge/src/places/projectFile.ts:80-89` · function · ×1 files · ×0 uses

```ts
export async function defaultBranch(repoRoot: string): Promise<{ branch: string; commit: string } | null>
```

The branch `origin/HEAD` names, else `main`, else `master`; its commit is the local one, else that of `origin`.

<a id="interface-findProjectPlaceFile"></a>

**`findProjectPlaceFile`** · `packages/harness-bridge/src/places/projectFile.ts:34-51` · function · ×1 files · ×1 uses

```ts
export async function findProjectPlaceFile(cwd: string): Promise<CommittedFile | null>
```

The nearest `.agents/place.md` from `cwd` up to the repository's root as committed on the default branch; null when there is none.
