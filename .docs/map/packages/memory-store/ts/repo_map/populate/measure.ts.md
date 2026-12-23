# `packages/memory-store/ts/repo_map/populate/measure.ts`

Measure: which files need a note, and how many Repomix tokens each one is.

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isInScope`](#interface-isInScope) | function | ×2 | ×4 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/populate/measure.ts:37-39` |
| [`measureTokens`](#interface-measureTokens) | function | ×1 | ×1 | Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`. | `packages/memory-store/ts/repo_map/populate/measure.ts:81-101` |
| [`needsNote`](#interface-needsNote) | function | ×1 | ×1 | Whether `file` lacks a note or its note is stale. | `packages/memory-store/ts/repo_map/populate/measure.ts:32-34` |
| [`populationCandidates`](#interface-populationCandidates) | function | ×1 | ×1 | Paths of the snapshot's files that need a note, or with isRewrite of all its files, sorted. | `packages/memory-store/ts/repo_map/populate/measure.ts:42-45` |
| [`MAX_FILE_TOKENS`](#interface-MAX_FILE_TOKENS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/measure.ts:29` |
| [`parseTokenCountTree`](#interface-parseTokenCountTree) | function | ×0 | ×0 | Pure: the files of Repomix's token count tree with their counts. | `packages/memory-store/ts/repo_map/populate/measure.ts:53-78` |

<a id="interface-isInScope"></a>

**`isInScope`** · `packages/memory-store/ts/repo_map/populate/measure.ts:37-39` · function · ×2 files · ×4 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

<a id="interface-measureTokens"></a>

**`measureTokens`** · `packages/memory-store/ts/repo_map/populate/measure.ts:81-101` · function · ×1 files · ×1 uses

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
