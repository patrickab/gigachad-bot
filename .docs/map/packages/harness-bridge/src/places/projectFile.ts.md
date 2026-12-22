# `packages/harness-bridge/src/places/projectFile.ts`

The project place (contract `places`): which `.agents/place.md` applies to a cwd, read as committed on the default…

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
| [`findProjectPlaceFile`](#interface-findProjectPlaceFile) | function | ×2 | ×1 | The nearest `.agents/place.md` from `cwd` upward (at most the repo root) on the default branch's tree; `null` when… | `packages/harness-bridge/src/places/projectFile.ts:36-53` |
| [`readCommittedFile`](#interface-readCommittedFile) | function | ×2 | ×1 | The text of `absolutePath` (a file under `repoRoot`) as committed at `commit`; `null` when it is absent there. | `packages/harness-bridge/src/places/projectFile.ts:56-65` |
| [`CommittedFile`](#interface-CommittedFile) | type | ×1 | ×2 |  | `packages/harness-bridge/src/places/projectFile.ts:10-18` |
| [`defaultBranch`](#interface-defaultBranch) | function | ×1 | ×0 | The repo's default branch and its commit: origin/HEAD's branch, else main, else master; the local branch first, else… | `packages/harness-bridge/src/places/projectFile.ts:82-91` |
| [`defaultBranchCommit`](#interface-defaultBranchCommit) | function | ×1 | ×0 | The commit of the repo's default branch (`defaultBranch`'s rule). | `packages/harness-bridge/src/places/projectFile.ts:94-96` |

<a id="interface-findProjectPlaceFile"></a>

**`findProjectPlaceFile`** · `packages/harness-bridge/src/places/projectFile.ts:36-53` · function · ×2 files · ×1 uses

```ts
export async function findProjectPlaceFile(cwd: string): Promise<CommittedFile | null>
```

The nearest `.agents/place.md` from `cwd` upward (at most the repo root) on the default branch's tree; `null` when `cwd` is in no git repo, the repo has no default branch, or no folder up to the root has one there. Throws `PlaceError` `unreadable` when git fails otherwise.

<a id="interface-readCommittedFile"></a>

**`readCommittedFile`** · `packages/harness-bridge/src/places/projectFile.ts:56-65` · function · ×2 files · ×1 uses

```ts
export async function readCommittedFile(repoRoot: string, commit: string, absolutePath: string): Promise<string | null>
```

The text of `absolutePath` (a file under `repoRoot`) as committed at `commit`; `null` when it is absent there.

<a id="interface-CommittedFile"></a>

**`CommittedFile`** · `packages/harness-bridge/src/places/projectFile.ts:10-18` · type · ×1 files · ×2 uses

```ts
export type CommittedFile
```

<a id="interface-defaultBranch"></a>

**`defaultBranch`** · `packages/harness-bridge/src/places/projectFile.ts:82-91` · function · ×1 files · ×0 uses

```ts
export async function defaultBranch(repoRoot: string): Promise<{ branch: string; commit: string } | null>
```

The repo's default branch and its commit: origin/HEAD's branch, else main, else master; the local branch first, else origin/<name>. The one rule every consumer uses.

<a id="interface-defaultBranchCommit"></a>

**`defaultBranchCommit`** · `packages/harness-bridge/src/places/projectFile.ts:94-96` · function · ×1 files · ×0 uses

```ts
export async function defaultBranchCommit(repoRoot: string): Promise<string | null>
```

The commit of the repo's default branch (`defaultBranch`'s rule).
