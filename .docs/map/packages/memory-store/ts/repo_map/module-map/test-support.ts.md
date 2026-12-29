# `packages/memory-store/ts/repo_map/module-map/test-support.ts`

Test helpers for repo-map: throwaway repositories, stored notes and overviews, and commands played within the test.

Starting processes was most of the CPU time of repo-map's tests. The helpers therefore let a test answer a command such as `factory` itself, and answer repeated git reads of an unchanged temporary repository from memory. They also store test notes and overviews and set environment variables that the cleanup puts back.

Consumes:
- A `git` executable and the Bun runtime
- That the code under test starts commands through `Bun.spawn`, which the helpers replace while a test world exists
- The map's own reads and writes of notes and overviews

Provides:
- Real temporary repositories with a test identity, file writing and committing
- Commands that a function of the test answers instead of a process
- A note stored on a file's present content, and an overview that follows the version HEAD shows
- One cleanup that removes the directories, the played commands and the remembered git answers, and restores `Bun.spawn` and the set environment variables

Invariants:
- A test must call the cleanup itself: nothing removes the directories, restores `Bun.spawn` or puts environment variables back automatically
- Every test gets its own copy of a repository, so changing one never reaches another test
- A remembered git read has all it depends on in its key: directory, arguments, and for `ls-files` the bytes of the index and of the exclude files
- Only `rev-parse --show-toplevel`, `rev-parse --git-common-dir` and `ls-files` with `--stage` or `-i` are remembered, only from a directory holding `.git`, without an own environment and with exit code 0

State:
- The list of created directories, the played commands, the remembered git answers and the replaced environment values, in module memory until the cleanup
- The content of each distinct starting repository, in module memory: git builds it once per process, later ones are written from memory

Facts:
- A played command is reached only from the test's own process: a child process finds a placeholder script that fails
- A command removed from disk or missing on PATH goes to the real `Bun.spawn` and fails there
- Its name matches no test file pattern, so it appears in the map although only tests use it
- Copies of the same starting repository share their commit sha
- The repositories hold no git hooks directory

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](../notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/test-support.ts`](../populate/test-support.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommandResult`](#interface-CommandResult) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:29-33` |
| [`playCommand`](#interface-playCommand) | function | ×1 | ×2 | Put a command at `path` that `play` answers within this process; a call from another process fails. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:178-183` |
| [`CommittedRepository`](#interface-CommittedRepository) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:24-27` |
| [`PlayedCommand`](#interface-PlayedCommand) | type | ×0 | ×0 | Plays one call of a command; a thrown error is a failing exit with the error on stderr. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:36` |
| [`TestWriteOptions`](#interface-TestWriteOptions) | type | ×0 | ×0 | Without `store` the repository's own store, without `root` the default one, without `author` a fixed test author. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:39` |
| [`cleanUpTestWorld`](#interface-cleanUpTestWorld) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:251-257` |
| [`commitAll`](#interface-commitAll) | function | ×0 | ×0 | Stage everything, commit, answer the new HEAD sha. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:132-136` |
| [`createCommittedRepository`](#interface-createCommittedRepository) | function | ×0 | ×0 | Create a repository with one commit that holds `files` (path -> content). | `packages/memory-store/ts/repo_map/module-map/test-support.ts:85-96` |
| [`createRepository`](#interface-createRepository) | function | ×0 | ×0 | Create an empty git repository; answer its absolute root. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:79-82` |
| [`createTemporaryDirectory`](#interface-createTemporaryDirectory) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:67-69` |
| [`git`](#interface-git) | function | ×0 | ×0 | Run git in `root`, throw on a non-zero exit, answer trimmed stdout. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:72-76` |
| [`setTestEnvironment`](#interface-setTestEnvironment) | function | ×0 | ×0 | Set a variable of `process.env` until `cleanUpTestWorld`. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:139-142` |
| [`writeRepositoryFile`](#interface-writeRepositoryFile) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:125-129` |
| [`writeTestNote`](#interface-writeTestNote) | function | ×0 | ×0 | Store a note on the present content of the file at `path`. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:153-159` |
| [`writeTestOverview`](#interface-writeTestOverview) | function | ×0 | ×0 | Store an overview of `directory` that follows the version the tree of HEAD shows now. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:162-175` |

<a id="interface-CommandResult"></a>

**`CommandResult`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:29-33` · interface · ×1 files · ×1 uses

```ts
export interface CommandResult
```

<a id="interface-playCommand"></a>

**`playCommand`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:178-183` · function · ×1 files · ×2 uses

```ts
export function playCommand(path: string, play: PlayedCommand): void
```

Put a command at `path` that `play` answers within this process; a call from another process fails.

<a id="interface-CommittedRepository"></a>

**`CommittedRepository`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:24-27` · interface · ×0 files · ×0 uses

```ts
export interface CommittedRepository
```

<a id="interface-PlayedCommand"></a>

**`PlayedCommand`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:36` · type · ×0 files · ×0 uses

```ts
export type PlayedCommand
```

Plays one call of a command; a thrown error is a failing exit with the error on stderr.

<a id="interface-TestWriteOptions"></a>

**`TestWriteOptions`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:39` · type · ×0 files · ×0 uses

```ts
export type TestWriteOptions
```

Without `store` the repository's own store, without `root` the default one, without `author` a fixed test author.

<a id="interface-cleanUpTestWorld"></a>

**`cleanUpTestWorld`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:251-257` · function · ×0 files · ×0 uses

```ts
export function cleanUpTestWorld(): void
```

<a id="interface-commitAll"></a>

**`commitAll`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:132-136` · function · ×0 files · ×0 uses

```ts
export function commitAll(root: string, message: string): string
```

Stage everything, commit, answer the new HEAD sha.

<a id="interface-createCommittedRepository"></a>

**`createCommittedRepository`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:85-96` · function · ×0 files · ×0 uses

```ts
export function createCommittedRepository(files: Record<string, string>): CommittedRepository
```

Create a repository with one commit that holds `files` (path -> content).

<a id="interface-createRepository"></a>

**`createRepository`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:79-82` · function · ×0 files · ×0 uses

```ts
export function createRepository(): string
```

Create an empty git repository; answer its absolute root.

<a id="interface-createTemporaryDirectory"></a>

**`createTemporaryDirectory`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:67-69` · function · ×0 files · ×0 uses

```ts
export function createTemporaryDirectory(): string
```

<a id="interface-git"></a>

**`git`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:72-76` · function · ×0 files · ×0 uses

```ts
export function git(root: string, ...args: string[]): string
```

Run git in `root`, throw on a non-zero exit, answer trimmed stdout.

<a id="interface-setTestEnvironment"></a>

**`setTestEnvironment`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:139-142` · function · ×0 files · ×0 uses

```ts
export function setTestEnvironment(name: string, value: string): void
```

Set a variable of `process.env` until `cleanUpTestWorld`.

<a id="interface-writeRepositoryFile"></a>

**`writeRepositoryFile`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:125-129` · function · ×0 files · ×0 uses

```ts
export function writeRepositoryFile(root: string, path: string, content: string): void
```

<a id="interface-writeTestNote"></a>

**`writeTestNote`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:153-159` · function · ×0 files · ×0 uses

```ts
export async function writeTestNote(repositoryDir: string, path: string, note: Partial<NoteText> = {}, options: TestWriteOptions = {}): Promise<void>
```

Store a note on the present content of the file at `path`.

<a id="interface-writeTestOverview"></a>

**`writeTestOverview`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:162-175` · function · ×0 files · ×0 uses

```ts
export async function writeTestOverview(
  repositoryDir: string,
  directory: DirectoryPath,
  parts: Partial<OverviewPartsWrite> = {},
  options: TestWriteOptions = {},
): Promise<void>
```

Store an overview of `directory` that follows the version the tree of HEAD shows now.
