# `packages/memory-store/ts/repo_map/cli/affected-tests.ts`

The `repo-map affected-tests` command: prints which test files a set of changed files can affect.

It lets a check run only the tests a change can reach. The command parses the arguments and prints the answer; the selection itself is made by repo-map's affected-tests module.

Consumes:
- A repository name or path, plus changed paths, a base commit or both

Provides:
- Text output: one test path per line, nothing for no affected test, or `all` with the reason on the second line
- JSON output: the whole answer on one line
- Exit 0 for every answer, 2 for a usage error

Invariants:
- A caller must handle `all`: it means the whole test suite has to run

Facts:
- Calling it with neither a base commit nor a changed path is a usage error, not an empty answer
- The first positional is always the repository, so a forgotten repository argument turns the first changed path into it
- Failures reject and the top-level command reports them with exit 1

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/cli/repository.ts`](repository.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/affected-tests.ts:64-75` |

<a id="interface-run"></a>

**`run`** · `packages/memory-store/ts/repo_map/cli/affected-tests.ts:64-75` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
