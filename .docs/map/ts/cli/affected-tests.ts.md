# `ts/cli/affected-tests.ts`

The `repo-map affected-tests` command: prints which test files changed paths can affect.

Loaded only by ts/cli.ts by dynamic import. Selects the repository by the render command's rule.

Consumes:
- affectedTests (ts/affected-tests.ts)
- resolveRepositoryArgument (ts/cli/repository.ts)

Provides:
- run(args) -> exit code

Invariants:
- First positional is the repository, the rest are changed paths; at least one path or --base is required
- Text output: sorted paths one per line, or `all` then the reason; --format json prints one JSON line
- Exit 0 for every answer including `all`; usage errors exit 2 and read nothing
- A flag value never starts with `-`

## Directory

- [`ts/cli/`](../cli.md)

## Imports

- [`ts/affected-tests.ts`](../affected-tests.ts.md)
- [`ts/cli/repository.ts`](repository.ts.md)

## Imported by

- [`ts/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `ts/cli/affected-tests.ts:64-75` |

<a id="interface-run"></a>

**`run`** · `ts/cli/affected-tests.ts:64-75` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
