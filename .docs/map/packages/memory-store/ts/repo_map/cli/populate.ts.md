# `packages/memory-store/ts/repo_map/cli/populate.ts`

The `repo-map populate` command: has agents write and check the map's pages and, on request, explore the code.

It turns the command line into a repository and options for the populate run, which sends scouts (read-only agents of the agent factory) over the repository to write missing or stale pages, check existing ones and, with a named exploration, search the code for findings. This file parses arguments, refuses contradictory ones, finds the repository and maps the outcome to an exit code.

Consumes:
- Exactly one repository, with optional path limits, single pages, token targets, one pass, an exploration name, a rewrite and a dry-run switch
- The rule shared by the repo-map commands for which repository a name or path means
- The list of exploring passes, whose names `--only` and the usage text take over

Provides:
- The run's report on stdout
- Exit 0 when complete, 1 when something was missed, left unchecked or left over after its retry or the run failed, 2 for usage and preflight errors
- A repository argument that selects no repository ends with exit 2 before any scout starts

Invariants:
- `--page` is accepted together with `--only check` and without `--path`
- `--rewrite` is refused with every `--only` that writes no page
- `--explore` is refused with `--only notes` and `--only overviews`, and required by `--only` with an exploring pass
- The run gets the top level of the repository, never the subdirectory given: the passes and the render take map paths relative to it

Facts:
- `--path` and `--page` are relative to the repository's root, also when the command runs in a subdirectory
- `--path` limits every pass with everything below a directory; `--page` names exact pages, `.` being the root overview
- An empty `--page` is refused, because an empty path is the root overview inside the run
- An exploration name that is no single path part is refused by the run's preflight, not here
- Files the packing tool skipped and pages no scout can check do not make a run fail

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/cli/repository.ts`](repository.ts.md)
- [`packages/memory-store/ts/repo_map/explore/index.ts`](../explore/index.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/populate.ts:117-134` |

<a id="interface-run"></a>

**`run`** · `packages/memory-store/ts/repo_map/cli/populate.ts:117-134` · function · ×0 files · ×0 uses

```ts
export async function run(argv: readonly string[]): Promise<number>
```
