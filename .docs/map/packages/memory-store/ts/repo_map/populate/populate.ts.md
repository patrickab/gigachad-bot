# `packages/memory-store/ts/repo_map/populate/populate.ts`

Runs `repo-map populate`: has a map's pages written and checked, the code explored on request, and the map rendered.

The command line calls this to have scouts (read-only agents) write what the map lacks and other scouts check the stored pages against the source. Notes are written and checked first, then overviews, because overviews are written from notes. With a named exploration, a stored collection of findings about the code, scouts then follow workflows and examine folder boundaries, and judges settle what was found. At the end the map is rendered into the repository's docs and the result reported. A run can be limited to one pass, to some paths or, for the check, to single pages.

Consumes:
- The absolute top level of the repository's worktree, which the caller has resolved
- The repomix command when the notes pass or the check runs, and the factory command unless it is a dry run
- The exploration plugin of memory-store for the findings' rendered report

Provides:
- The report text, ending with the exploration's report in an exploring run that is no dry run, and whether the run was complete
- A distinct error for usage and prerequisite problems, among them a repository without a commit, raised before any scout starts

Invariants:
- The order is notes, check of notes, overviews, check of overviews, workflows, decoupling, judges
- The exploration is started before the first pass, because the exploring passes fail on one that does not exist and a check drops its findings; a dry run never starts one
- A page whose writing scout of this run may still run gets no check scout: two scouts must not hold the same page
- The only paths written in the repository are the rendered map under .docs; a dry run writes nothing there
- What scouts wrote is kept, and the map is rendered, even when some pages were missed or left unchecked

State:
- A temporary work directory outside the repository, removed after a complete run and after a prerequisite error, otherwise kept and named in the report or error

Facts:
- Given a subdirectory instead of the top level, the notes pass skips every file and the render lands in that subdirectory's .docs; nothing here checks for it
- The commands are looked up on the PATH environment variable
- Complete means that no file and no directory asked of a scout was missed, no page left unchecked, the workflow list came about and no workflow, folder or finding was left over; files skipped by Repomix or too large do not make a run incomplete
- Findings that stay proposed because the judge pass did not run do not make a run incomplete
- The workflow, decoupling and judge passes never run without an exploration name, also when all passes are asked for
- When a writing scout may still run, all pages of its group are held back from the check, also when it was the retry and had only some of them
- A dry run still needs repomix when it plans notes or the check, because it measures the files
- A dry run predicts the overview groups and the checks from the map as it is now, and the exploring passes from the map and the exploration
- A scope path that holds no file of the map is refused, and so is a page that is neither a file nor a directory of it
- The overviews of directories above the scope are left alone

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/types.ts`](../checks/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](../explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](../explore/judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/split.ts`](../scouting/split.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_OVERVIEW_TARGET_TOKENS`](#interface-DEFAULT_OVERVIEW_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:74` |
| [`DEFAULT_TARGET_TOKENS`](#interface-DEFAULT_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:73` |
| [`EXPLORING_PASSES`](#interface-EXPLORING_PASSES) | constant | ×1 | ×2 | The passes that run only with an exploration, in run order. | `packages/memory-store/ts/repo_map/populate/populate.ts:71` |
| [`PopulateOptions`](#interface-PopulateOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` |
| [`PreflightError`](#interface-PreflightError) | class | ×1 | ×2 | A usage or preflight problem, found before any work started. | `packages/memory-store/ts/repo_map/populate/populate.ts:101` |
| [`populate`](#interface-populate) | function | ×1 | ×1 | Populate the map of the repository whose worktree has the top level `repositoryDir` (absolute). | `packages/memory-store/ts/repo_map/populate/populate.ts:131-148` |
| [`PopulateResult`](#interface-PopulateResult) | interface | ×0 | ×0 | report: the text for stdout; isComplete: nothing a scout was asked for is left over (always true for a dry run). | `packages/memory-store/ts/repo_map/populate/populate.ts:95-98` |

<a id="interface-DEFAULT_OVERVIEW_TARGET_TOKENS"></a>

**`DEFAULT_OVERVIEW_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/populate.ts:74` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_OVERVIEW_TARGET_TOKENS
```

<a id="interface-DEFAULT_TARGET_TOKENS"></a>

**`DEFAULT_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/populate.ts:73` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_TARGET_TOKENS
```

<a id="interface-EXPLORING_PASSES"></a>

**`EXPLORING_PASSES`** · `packages/memory-store/ts/repo_map/populate/populate.ts:71` · constant · ×1 files · ×2 uses

```ts
export const EXPLORING_PASSES: readonly PassName[]
```

The passes that run only with an exploration, in run order.

<a id="interface-PopulateOptions"></a>

**`PopulateOptions`** · `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` · interface · ×1 files · ×2 uses

```ts
export interface PopulateOptions
```

<a id="interface-PreflightError"></a>

**`PreflightError`** · `packages/memory-store/ts/repo_map/populate/populate.ts:101` · class · ×1 files · ×2 uses

```ts
export class PreflightError extends Error
```

A usage or preflight problem, found before any work started.

<a id="interface-populate"></a>

**`populate`** · `packages/memory-store/ts/repo_map/populate/populate.ts:131-148` · function · ×1 files · ×1 uses

```ts
export async function populate(repositoryDir: string, options: PopulateOptions): Promise<PopulateResult>
```

Populate the map of the repository whose worktree has the top level `repositoryDir` (absolute).

<a id="interface-PopulateResult"></a>

**`PopulateResult`** · `packages/memory-store/ts/repo_map/populate/populate.ts:95-98` · interface · ×0 files · ×0 uses

```ts
export interface PopulateResult
```

report: the text for stdout; isComplete: nothing a scout was asked for is left over (always true for a dry run).
