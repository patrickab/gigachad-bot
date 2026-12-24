# `packages/memory-store/ts/repo_map/module-map/test-support.ts`

Test helpers that create throwaway git repositories and temporary directories for repo-map's tests.

Consumes:
- A `git` executable and the Bun runtime

Provides:
- Real temporary repositories with a test identity, file writing and committing
- One cleanup that removes every directory the helpers created

Invariants:
- A test must call the cleanup itself: nothing removes the directories automatically
- Every test gets its own copy of a repository, so changing one never reaches another test

State:
- The list of created directories, in module memory
- The content of each distinct starting repository, in module memory: git builds it once per process, later ones are written from memory

Facts:
- Its name matches no test file pattern, so it appears in the map although only tests use it
- Copies of the same starting repository share their commit sha
- The repositories hold no git hooks directory

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cleanUpTestWorld`](#interface-cleanUpTestWorld) | function | ×0 | ×0 | Remove every directory the helpers created. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:49-51` |
| [`commitAll`](#interface-commitAll) | function | ×0 | ×0 | Stage everything, commit, answer the new HEAD sha. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:42-46` |
| [`createRepository`](#interface-createRepository) | function | ×0 | ×0 | Create a git repository in a fresh temporary directory; answer its absolute root. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:27-33` |
| [`createTemporaryDirectory`](#interface-createTemporaryDirectory) | function | ×0 | ×0 | A fresh empty temporary directory, e.g. the memory-store root of a test; answer its absolute path. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:15-17` |
| [`git`](#interface-git) | function | ×0 | ×0 | Run git in `root`, throw on a non-zero exit, answer trimmed stdout. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:20-24` |
| [`writeRepositoryFile`](#interface-writeRepositoryFile) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:35-39` |

<a id="interface-cleanUpTestWorld"></a>

**`cleanUpTestWorld`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:49-51` · function · ×0 files · ×0 uses

```ts
export function cleanUpTestWorld(): void
```

Remove every directory the helpers created.

<a id="interface-commitAll"></a>

**`commitAll`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:42-46` · function · ×0 files · ×0 uses

```ts
export function commitAll(root: string, message: string): string
```

Stage everything, commit, answer the new HEAD sha.

<a id="interface-createRepository"></a>

**`createRepository`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:27-33` · function · ×0 files · ×0 uses

```ts
export function createRepository(): string
```

Create a git repository in a fresh temporary directory; answer its absolute root.

<a id="interface-createTemporaryDirectory"></a>

**`createTemporaryDirectory`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:15-17` · function · ×0 files · ×0 uses

```ts
export function createTemporaryDirectory(): string
```

A fresh empty temporary directory, e.g. the memory-store root of a test; answer its absolute path.

<a id="interface-git"></a>

**`git`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:20-24` · function · ×0 files · ×0 uses

```ts
export function git(root: string, ...args: string[]): string
```

Run git in `root`, throw on a non-zero exit, answer trimmed stdout.

<a id="interface-writeRepositoryFile"></a>

**`writeRepositoryFile`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:35-39` · function · ×0 files · ×0 uses

```ts
export function writeRepositoryFile(root: string, path: string, content: string): void
```
