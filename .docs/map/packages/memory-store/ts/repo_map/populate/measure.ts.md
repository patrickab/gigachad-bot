# `packages/memory-store/ts/repo_map/populate/measure.ts`

Decides which files a populate run writes notes for and measures how many tokens each one has.

The token counts let the run cut the work into groups one scout (a read-only agent) can read. Files that cannot be packed or are too big for a scout are set apart so that the report can name them.

Consumes:
- The whole-map snapshot, which already leaves out test files and ignored paths
- The repomix command and the text of its token count tree

Provides:
- The files that need a note, the check whether a path lies in the run's scope, and the measured sizes

Invariants:
- Repomix always gets an output path in the work directory; without one it writes a file into the repository
- A measured file that was not asked for is an error

Facts:
- A file with only a header comment still needs a note: only a note stores the hash that shows when it goes stale
- A file whose imports changed (state check) is no candidate; in a rewrite every file is one
- The parser depends on the exact layout of Repomix's tree and throws on a line it does not know
- Repomix silently leaves out missing, binary and ignored files; these are reported as skipped
- Files above 100,000 tokens get no scout
- The current environment is passed to the child process explicitly; otherwise Bun looks up repomix on the PATH the process started with

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](../explore/judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isInScope`](#interface-isInScope) | function | ×6 | ×9 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/populate/measure.ts:37-39` |
| [`measureTokens`](#interface-measureTokens) | function | ×2 | ×2 | Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`. | `packages/memory-store/ts/repo_map/populate/measure.ts:81-101` |
| [`needsNote`](#interface-needsNote) | function | ×1 | ×1 | Whether `file` lacks a note or its note is stale. | `packages/memory-store/ts/repo_map/populate/measure.ts:32-34` |
| [`populationCandidates`](#interface-populationCandidates) | function | ×1 | ×1 | Paths of the snapshot's files that need a note, or with isRewrite of all its files, sorted. | `packages/memory-store/ts/repo_map/populate/measure.ts:42-45` |
| [`MAX_FILE_TOKENS`](#interface-MAX_FILE_TOKENS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/measure.ts:29` |
| [`parseTokenCountTree`](#interface-parseTokenCountTree) | function | ×0 | ×0 | Pure: the files of Repomix's token count tree with their counts. | `packages/memory-store/ts/repo_map/populate/measure.ts:53-78` |

<a id="interface-isInScope"></a>

**`isInScope`** · `packages/memory-store/ts/repo_map/populate/measure.ts:37-39` · function · ×6 files · ×9 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

<a id="interface-measureTokens"></a>

**`measureTokens`** · `packages/memory-store/ts/repo_map/populate/measure.ts:81-101` · function · ×2 files · ×2 uses

```ts
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement>
```

Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`.

<a id="interface-needsNote"></a>

**`needsNote`** · `packages/memory-store/ts/repo_map/populate/measure.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function needsNote(file: FileEntry): boolean
```

Whether `file` lacks a note or its note is stale.

<a id="interface-populationCandidates"></a>

**`populationCandidates`** · `packages/memory-store/ts/repo_map/populate/measure.ts:42-45` · function · ×1 files · ×1 uses

```ts
export function populationCandidates(files: readonly FileEntry[], isRewrite: boolean): string[]
```

Paths of the snapshot's files that need a note, or with isRewrite of all its files, sorted.

<a id="interface-MAX_FILE_TOKENS"></a>

**`MAX_FILE_TOKENS`** · `packages/memory-store/ts/repo_map/populate/measure.ts:29` · constant · ×0 files · ×0 uses

```ts
export const MAX_FILE_TOKENS
```

<a id="interface-parseTokenCountTree"></a>

**`parseTokenCountTree`** · `packages/memory-store/ts/repo_map/populate/measure.ts:53-78` · function · ×0 files · ×0 uses

```ts
export function parseTokenCountTree(output: string): SizedFile[]
```

Pure: the files of Repomix's token count tree with their counts.
