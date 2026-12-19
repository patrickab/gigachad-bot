# `ts/module-map/test-support.ts`

Test helpers that create temporary git repositories and directories and clean them up.

Shared by tests across repo-map; no production code imports it.

Consumes:
- git and Bun.spawnSync
- node:fs and node:os temp directories

Provides:
- createRepository, createTemporaryDirectory, writeRepositoryFile, commitAll, git, cleanUpTestWorld

State:
- Module-level list of the temporary directories created, removed by cleanUpTestWorld

## Directory

- [`ts/module-map/`](../module-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cleanUpTestWorld`](#interface-cleanUpTestWorld) | function | ×0 | ×0 | Remove every directory the helpers created. | `ts/module-map/test-support.ts:49-51` |
| [`commitAll`](#interface-commitAll) | function | ×0 | ×0 | Stage everything, commit, answer the new HEAD sha. | `ts/module-map/test-support.ts:42-46` |
| [`createRepository`](#interface-createRepository) | function | ×0 | ×0 | Create a git repository in a fresh temporary directory; answer its absolute root. | `ts/module-map/test-support.ts:27-33` |
| [`createTemporaryDirectory`](#interface-createTemporaryDirectory) | function | ×0 | ×0 | A fresh empty temporary directory, e.g. the memory-store root of a test; answer its absolute path. | `ts/module-map/test-support.ts:15-17` |
| [`git`](#interface-git) | function | ×0 | ×0 | Run git in `root`, throw on a non-zero exit, answer trimmed stdout. | `ts/module-map/test-support.ts:20-24` |
| [`writeRepositoryFile`](#interface-writeRepositoryFile) | function | ×0 | ×0 |  | `ts/module-map/test-support.ts:35-39` |

<a id="interface-cleanUpTestWorld"></a>

**`cleanUpTestWorld`** · `ts/module-map/test-support.ts:49-51` · function · ×0 files · ×0 uses

```ts
export function cleanUpTestWorld(): void
```

Remove every directory the helpers created.

<a id="interface-commitAll"></a>

**`commitAll`** · `ts/module-map/test-support.ts:42-46` · function · ×0 files · ×0 uses

```ts
export function commitAll(root: string, message: string): string
```

Stage everything, commit, answer the new HEAD sha.

<a id="interface-createRepository"></a>

**`createRepository`** · `ts/module-map/test-support.ts:27-33` · function · ×0 files · ×0 uses

```ts
export function createRepository(): string
```

Create a git repository in a fresh temporary directory; answer its absolute root.

<a id="interface-createTemporaryDirectory"></a>

**`createTemporaryDirectory`** · `ts/module-map/test-support.ts:15-17` · function · ×0 files · ×0 uses

```ts
export function createTemporaryDirectory(): string
```

A fresh empty temporary directory, e.g. the memory-store root of a test; answer its absolute path.

<a id="interface-git"></a>

**`git`** · `ts/module-map/test-support.ts:20-24` · function · ×0 files · ×0 uses

```ts
export function git(root: string, ...args: string[]): string
```

Run git in `root`, throw on a non-zero exit, answer trimmed stdout.

<a id="interface-writeRepositoryFile"></a>

**`writeRepositoryFile`** · `ts/module-map/test-support.ts:35-39` · function · ×0 files · ×0 uses

```ts
export function writeRepositoryFile(root: string, path: string, content: string): void
```
