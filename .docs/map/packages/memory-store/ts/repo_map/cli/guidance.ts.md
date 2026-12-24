# `packages/memory-store/ts/repo_map/cli/guidance.ts`

The `repo-map guidance` command: prints the instructions someone writing map notes for a repository receives.

Consumes:
- A repository path, the current directory by default

Provides:
- The writer instructions on stdout; exit 2 for a usage error

Facts:
- The argument is only ever a path: unlike the other commands it accepts no known repository name
- It writes nothing except the store's record of the checkout
- Instructions over their size limit make the command fail

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](../notes/guidance.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/guidance.ts:14-23` |

<a id="interface-run"></a>

**`run`** · `packages/memory-store/ts/repo_map/cli/guidance.ts:14-23` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
