# `packages/memory-store/ts/repo_map/module-map/test-support.ts`

Test helpers for repo-map: throwaway git repositories, temporary directories and commands played within the test.

Starting processes was most of the CPU time of repo-map's tests. The helpers therefore let a test answer a command such as `factory` itself, and answer repeated git reads of an unchanged temporary repository from memory.

Consumes:
- A `git` executable and the Bun runtime
- That the code under test starts commands through `Bun.spawn`, which the helpers replace while a test world exists

Provides:
- Real temporary repositories with a test identity, file writing and committing
- Commands that a function of the test answers instead of a process
- One cleanup that removes the directories, the played commands and the remembered git answers, and restores `Bun.spawn`

Invariants:
- A test must call the cleanup itself: nothing removes the directories or restores `Bun.spawn` automatically
- Every test gets its own copy of a repository, so changing one never reaches another test
- A remembered git read has all it depends on in its key: directory, arguments, and for `ls-files` the bytes of the index and of the exclude files
- Only `rev-parse --show-toplevel`, `rev-parse --git-common-dir` and `ls-files` with `--stage` or `-i` are remembered, only from a directory holding `.git`, without an own environment and with exit code 0

State:
- The list of created directories, the played commands and the remembered git answers, in module memory until the cleanup
- The content of each distinct starting repository, in module memory: git builds it once per process, later ones are written from memory

Facts:
- A played command is reached only from the test's own process: a child process finds a placeholder script that fails
- A command removed from disk or missing on PATH goes to the real `Bun.spawn` and fails there
- Its name matches no test file pattern, so it appears in the map although only tests use it
- Copies of the same starting repository share their commit sha
- The repositories hold no git hooks directory

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/test-support.ts`](../populate/test-support.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`playCommand`](#interface-playCommand) | function | ×1 | ×2 | Put a command at `path` that `play` answers within this process; only a call from this process reaches it. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:130-135` |
| [`CommandResult`](#interface-CommandResult) | interface | ×0 | ×0 | What a command leaves when it ends. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:26-30` |
| [`CommittedRepository`](#interface-CommittedRepository) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:20-23` |
| [`PlayedCommand`](#interface-PlayedCommand) | type | ×0 | ×0 | Plays one call of a command; a thrown error is a failing exit with the error on stderr. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:33` |
| [`cleanUpTestWorld`](#interface-cleanUpTestWorld) | function | ×0 | ×0 | Remove every directory the helpers created and every command they play. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:205-210` |
| [`commitAll`](#interface-commitAll) | function | ×0 | ×0 | Stage everything, commit, answer the new HEAD sha. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:123-127` |
| [`createCommittedRepository`](#interface-createCommittedRepository) | function | ×0 | ×0 | Create a repository whose only commit holds `files` (path -> content). | `packages/memory-store/ts/repo_map/module-map/test-support.ts:76-87` |
| [`createRepository`](#interface-createRepository) | function | ×0 | ×0 | Create a git repository in a fresh temporary directory; answer its absolute root. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:70-73` |
| [`createTemporaryDirectory`](#interface-createTemporaryDirectory) | function | ×0 | ×0 | A fresh empty temporary directory, e.g. the memory-store root of a test; answer its absolute path. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:58-60` |
| [`git`](#interface-git) | function | ×0 | ×0 | Run git in `root`, throw on a non-zero exit, answer trimmed stdout. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:63-67` |
| [`writeRepositoryFile`](#interface-writeRepositoryFile) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:116-120` |

<a id="interface-playCommand"></a>

**`playCommand`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:130-135` · function · ×1 files · ×2 uses

```ts
export function playCommand(path: string, play: PlayedCommand): void
```

Put a command at `path` that `play` answers within this process; only a call from this process reaches it.

<a id="interface-CommandResult"></a>

**`CommandResult`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:26-30` · interface · ×0 files · ×0 uses

```ts
export interface CommandResult
```

What a command leaves when it ends.

<a id="interface-CommittedRepository"></a>

**`CommittedRepository`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:20-23` · interface · ×0 files · ×0 uses

```ts
export interface CommittedRepository
```

<a id="interface-PlayedCommand"></a>

**`PlayedCommand`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:33` · type · ×0 files · ×0 uses

```ts
export type PlayedCommand
```

Plays one call of a command; a thrown error is a failing exit with the error on stderr.

<a id="interface-cleanUpTestWorld"></a>

**`cleanUpTestWorld`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:205-210` · function · ×0 files · ×0 uses

```ts
export function cleanUpTestWorld(): void
```

Remove every directory the helpers created and every command they play.

<a id="interface-commitAll"></a>

**`commitAll`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:123-127` · function · ×0 files · ×0 uses

```ts
export function commitAll(root: string, message: string): string
```

Stage everything, commit, answer the new HEAD sha.

<a id="interface-createCommittedRepository"></a>

**`createCommittedRepository`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:76-87` · function · ×0 files · ×0 uses

```ts
export function createCommittedRepository(files: Record<string, string>): CommittedRepository
```

Create a repository whose only commit holds `files` (path -> content).

<a id="interface-createRepository"></a>

**`createRepository`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:70-73` · function · ×0 files · ×0 uses

```ts
export function createRepository(): string
```

Create a git repository in a fresh temporary directory; answer its absolute root.

<a id="interface-createTemporaryDirectory"></a>

**`createTemporaryDirectory`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:58-60` · function · ×0 files · ×0 uses

```ts
export function createTemporaryDirectory(): string
```

A fresh empty temporary directory, e.g. the memory-store root of a test; answer its absolute path.

<a id="interface-git"></a>

**`git`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:63-67` · function · ×0 files · ×0 uses

```ts
export function git(root: string, ...args: string[]): string
```

Run git in `root`, throw on a non-zero exit, answer trimmed stdout.

<a id="interface-writeRepositoryFile"></a>

**`writeRepositoryFile`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:116-120` · function · ×0 files · ×0 uses

```ts
export function writeRepositoryFile(root: string, path: string, content: string): void
```
