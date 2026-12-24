# `packages/memory-store/ts/repo_map/populate/populate.ts`

Runs `repo-map populate`: fills a repository's map with file notes, then overviews, then renders it.

The command line calls this to have scouts (read-only agents) write what the map lacks. It checks the prerequisites, measures and groups the files, runs the notes pass and then the overviews pass, renders the map into the repository's docs and reports the result.

Consumes:
- A repository path, or the name of a repository the map knows
- The repomix command when the notes pass runs, and the factory command unless it is a dry run

Provides:
- The report text and whether the run was complete
- A distinct error for usage and prerequisite problems, raised before any scout starts

Invariants:
- Overviews run after notes, because they are written from them
- The only paths written in the repository are the rendered map under .docs; a dry run writes nothing there
- What scouts wrote is kept, and the map is rendered, even when some files or directories were missed

State:
- A temporary work directory outside the repository, removed after a complete run and otherwise kept and named in the report or error

Facts:
- Complete means that nothing asked of a scout was missed; files skipped by Repomix or too large do not make a run incomplete
- A dry run still needs repomix, because it measures the files
- A scope path that holds no file of the map is refused
- The overviews of directories above the scope are left alone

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
