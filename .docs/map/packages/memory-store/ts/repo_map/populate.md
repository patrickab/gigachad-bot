# `packages/memory-store/ts/repo_map/populate`

The `repo-map populate` command: has agents write and check a repository's map and, on request, explore its code.

It fills a map in bulk instead of file by file. The writing is done by scouts, read-only agents that the agent factory starts on request; the checks and the exploring passes lie in `checks` and `explore`, which run their scouts with the same kit.

A run first finds the files that need a note, has their size measured and divides them into groups one scout can handle. Each group's source is packed into text parts, and a scout writes the notes from them. Other scouts then check the notes against the source, before overviews are written from them. Overviews follow from the deepest directories up, because each one builds on the overviews below it, and are checked as well. After each writing round the map itself, not the scout's report, shows what was written, and missed paths get one retry unless their scout may still run. In a run with a named exploration, further scouts then search the code for findings and judges settle them. Finally the map is rendered into the repository's `.docs` and a report names everything missed, unchecked, skipped, too large or left over. A dry run starts no scout and renders nothing: it lists what each pass would do. A run can also be limited to one of its passes. The temporary work directory is kept when the run is incomplete.

## Boundaries

- Writes nothing into the repository except the rendered map; Repomix must always get an output path outside it

## Where to change

- Change which files need a note, what note-writing scouts are told or how their work is checked: `packages/memory-store/ts/repo_map/populate/fan-out.ts`
- Change which directories need an overview or what overview-writing scouts are told: `packages/memory-store/ts/repo_map/populate/overview-pass.ts`
- Change the default size of a scout's work, the order of the passes or when a run counts as complete: `packages/memory-store/ts/repo_map/populate/populate.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`fan-out.ts`](populate/fan-out.ts.md)             | Chooses the files that need a note and has scouts (read-only agents) write the notes, one scout per group of files. |
| [`overview-pass.ts`](populate/overview-pass.ts.md) | Has scouts (read-only agents) write the directory overviews of a populate run, from the deepest level up. |
| [`populate.ts`](populate/populate.ts.md)           | Runs `repo-map populate`: has a map's pages written and checked, the code explored on request, and the map rendered. |
| [`report.ts`](populate/report.ts.md)               | Formats what `repo-map populate` prints: the preview of a dry run and the final report of a run. |
| [`test-support.ts`](populate/test-support.ts.md)   | Test helpers that play the agent factory and Repomix, and the agents that write and check a map. |
| [`types.ts`](populate/types.ts.md)                 | The data shapes only the steps of a populate run share: the outcome of a notes group and the names of the passes. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/scouting/`](scouting.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_OVERVIEW_TARGET_TOKENS`](populate/populate.ts.md#interface-DEFAULT_OVERVIEW_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:74` |
| [`DEFAULT_TARGET_TOKENS`](populate/populate.ts.md#interface-DEFAULT_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:73` |
| [`EXPLORING_PASSES`](populate/populate.ts.md#interface-EXPLORING_PASSES) | constant | ×1 | ×2 | The passes that run only with an exploration, in run order. | `packages/memory-store/ts/repo_map/populate/populate.ts:71` |
| [`PassName`](populate/types.ts.md#interface-PassName) | type | ×1 | ×3 | One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or a… | `packages/memory-store/ts/repo_map/populate/types.ts:18` |
| [`PopulateOptions`](populate/populate.ts.md#interface-PopulateOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` |
| [`PreflightError`](populate/populate.ts.md#interface-PreflightError) | class | ×1 | ×2 | A usage or preflight problem, found before any work started. | `packages/memory-store/ts/repo_map/populate/populate.ts:101` |
| [`populate`](populate/populate.ts.md#interface-populate) | function | ×1 | ×1 | Populate the map of the repository whose worktree has the top level `repositoryDir` (absolute). | `packages/memory-store/ts/repo_map/populate/populate.ts:131-148` |

**`DEFAULT_OVERVIEW_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/populate.ts:74` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_OVERVIEW_TARGET_TOKENS
```

**`DEFAULT_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/populate.ts:73` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_TARGET_TOKENS
```

**`EXPLORING_PASSES`** · `packages/memory-store/ts/repo_map/populate/populate.ts:71` · constant · ×1 files · ×2 uses

```ts
export const EXPLORING_PASSES: readonly PassName[]
```

The passes that run only with an exploration, in run order.

**`PassName`** · `packages/memory-store/ts/repo_map/populate/types.ts:18` · type · ×1 files · ×3 uses

```ts
export type PassName
```

One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or a search for findings about the code (workflows, decoupling) and its judges.

**`PopulateOptions`** · `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` · interface · ×1 files · ×2 uses

```ts
export interface PopulateOptions
```

**`PreflightError`** · `packages/memory-store/ts/repo_map/populate/populate.ts:101` · class · ×1 files · ×2 uses

```ts
export class PreflightError extends Error
```

A usage or preflight problem, found before any work started.

**`populate`** · `packages/memory-store/ts/repo_map/populate/populate.ts:131-148` · function · ×1 files · ×1 uses

```ts
export async function populate(repositoryDir: string, options: PopulateOptions): Promise<PopulateResult>
```

Populate the map of the repository whose worktree has the top level `repositoryDir` (absolute).
