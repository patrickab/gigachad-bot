# `packages/memory-store/ts/repo_map/cli/populate.ts`

The `repo-map populate` command: has agents write the map's file notes and directory overviews.

It turns the command line into options for the populate run, which sends scouts (read-only agents of the agent factory) over the repository: first a note per file, then the directory overviews. This file parses arguments and maps the outcome to an exit code.

Consumes:
- Exactly one repository, with optional path limits, token targets, a single pass, a rewrite and a dry-run switch

Provides:
- The run's report on stdout
- Exit 0 when complete, 1 when a file or directory was still missed after its retry or the run failed, 2 for usage and preflight errors

Facts:
- `--path` limits both passes and `--rewrite` applies to both
- Files the packing tool skipped do not make a run fail

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/populate/overview-views.ts`](../populate/overview-views.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/split.ts`](../populate/split.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/populate.ts:69-85` |

<a id="interface-run"></a>

**`run`** · `packages/memory-store/ts/repo_map/cli/populate.ts:69-85` · function · ×0 files · ×0 uses

```ts
export async function run(argv: readonly string[]): Promise<number>
```
