# `packages/memory-store/ts/repo_map/populate/populate.ts`

The run of `repo-map populate`: resolves the repository, checks the preflight, runs the notes pass (measure -> split ->…

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)
- [`packages/memory-store/ts/repo_map/populate/split.ts`](split.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PopulateOptions`](#interface-PopulateOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:35-49` |
| [`PreflightError`](#interface-PreflightError) | class | ×1 | ×1 | A usage or preflight problem, found before any work started. | `packages/memory-store/ts/repo_map/populate/populate.ts:58` |
| [`populate`](#interface-populate) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` |
| [`PopulateResult`](#interface-PopulateResult) | interface | ×0 | ×0 | report: the text for stdout; isComplete: no file and no directory was missed (always true for a dry run). | `packages/memory-store/ts/repo_map/populate/populate.ts:52-55` |

<a id="interface-PopulateOptions"></a>

**`PopulateOptions`** · `packages/memory-store/ts/repo_map/populate/populate.ts:35-49` · interface · ×1 files · ×2 uses

```ts
export interface PopulateOptions
```

<a id="interface-PreflightError"></a>

**`PreflightError`** · `packages/memory-store/ts/repo_map/populate/populate.ts:58` · class · ×1 files · ×1 uses

```ts
export class PreflightError extends Error
```

A usage or preflight problem, found before any work started.

<a id="interface-populate"></a>

**`populate`** · `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` · function · ×1 files · ×1 uses

```ts
export async function populate(options: PopulateOptions): Promise<PopulateResult>
```

<a id="interface-PopulateResult"></a>

**`PopulateResult`** · `packages/memory-store/ts/repo_map/populate/populate.ts:52-55` · interface · ×0 files · ×0 uses

```ts
export interface PopulateResult
```

report: the text for stdout; isComplete: no file and no directory was missed (always true for a dry run).
