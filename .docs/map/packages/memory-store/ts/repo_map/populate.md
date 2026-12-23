# `packages/memory-store/ts/repo_map/populate`

?

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`fan-out.ts`](populate/fan-out.ts.md)               | The notes pass's scouts: packs each group, runs one scout per group through the scout engine, checks the group's files… |
| [`measure.ts`](populate/measure.ts.md)               | Measure: which files need a note, and how many Repomix tokens each one is. |
| [`overview-pass.ts`](populate/overview-pass.ts.md)   | The overviews pass: writes directory overviews through scouts, depth by depth from the deepest directory up to the root. |
| [`overview-views.ts`](populate/overview-views.ts.md) | What the overviews pass knows about directories: which need an overview, the predicted candidates of a run, the view… |
| [`pack.ts`](populate/pack.ts.md)                     | Packs a group's files for a scout: a header of each file's repo-map content hash, then Repomix's xml pack, delivered as… |
| [`populate.ts`](populate/populate.ts.md)             | The run of `repo-map populate`: resolves the repository, checks the preflight, runs the notes pass (measure -> split ->… |
| [`report.ts`](populate/report.ts.md)                 | Formats what `repo-map populate` prints on stdout: the dry-run listing and the report of a run (pure). |
| [`scout-rounds.ts`](populate/scout-rounds.ts.md)     | The scout engine: starts scouts through the factory command, reads each answer into a ScoutRun, checks every job… |
| [`split.ts`](populate/split.ts.md)                   | Pure split of measured files into scout groups near a token target. |
| [`types.ts`](populate/types.ts.md)                   | Shapes shared by the populate modules (types only, no behaviour). |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_OVERVIEW_TARGET_TOKENS`](populate/overview-views.ts.md#interface-DEFAULT_OVERVIEW_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` |
| [`DEFAULT_TARGET_TOKENS`](populate/split.ts.md#interface-DEFAULT_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/split.ts:13` |
| [`PassName`](populate/types.ts.md#interface-PassName) | type | ×1 | ×2 | One pass of a run: the notes of files, or the overviews of directories. | `packages/memory-store/ts/repo_map/populate/types.ts:52` |
| [`PopulateOptions`](populate/populate.ts.md#interface-PopulateOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:35-49` |
| [`PreflightError`](populate/populate.ts.md#interface-PreflightError) | class | ×1 | ×1 | A usage or preflight problem, found before any work started. | `packages/memory-store/ts/repo_map/populate/populate.ts:58` |
| [`populate`](populate/populate.ts.md#interface-populate) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` |

**`DEFAULT_OVERVIEW_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_OVERVIEW_TARGET_TOKENS
```

**`DEFAULT_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/split.ts:13` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_TARGET_TOKENS
```

**`PassName`** · `packages/memory-store/ts/repo_map/populate/types.ts:52` · type · ×1 files · ×2 uses

```ts
export type PassName
```

One pass of a run: the notes of files, or the overviews of directories.

**`PopulateOptions`** · `packages/memory-store/ts/repo_map/populate/populate.ts:35-49` · interface · ×1 files · ×2 uses

```ts
export interface PopulateOptions
```

**`PreflightError`** · `packages/memory-store/ts/repo_map/populate/populate.ts:58` · class · ×1 files · ×1 uses

```ts
export class PreflightError extends Error
```

A usage or preflight problem, found before any work started.

**`populate`** · `packages/memory-store/ts/repo_map/populate/populate.ts:76-92` · function · ×1 files · ×1 uses

```ts
export async function populate(options: PopulateOptions): Promise<PopulateResult>
```
