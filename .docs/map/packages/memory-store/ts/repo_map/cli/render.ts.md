# `packages/memory-store/ts/repo_map/cli/render.ts`

The `repo-map render` command: writes a repository's map as markdown files.

It makes the map readable without repo-map's tools, by default in the repository's `.docs` directory. The rendering itself happens in the render module; this file parses arguments and reports what changed.

Consumes:
- A known repository name or a directory, and an optional output directory

Provides:
- One stdout line per file, `written <path>` or `removed <path>`, relative to the output directory
- Exit 0 also when files parsed with errors; 2 for a usage error

Facts:
- The render also removes files below `map/` of the output directory that are no page of the map, listed as `removed`; files outside `map/` are not removed
- Files that parsed with errors are listed on stderr only, so stdout stays machine-readable
- `--out` is resolved against the current directory, not the repository

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/cli/repository.ts`](repository.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](../render/render.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/render.ts:48-65` |

<a id="interface-run"></a>

**`run`** · `packages/memory-store/ts/repo_map/cli/render.ts:48-65` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
