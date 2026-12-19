# `ts/cli/guidance.ts`

The `repo-map guidance` command: prints the instructions a note writer of the repository receives.

Consumes:
- readWriterGuidance (ts/notes/guidance.ts)

Provides:
- run(args) -> exit code

Invariants:
- Accepts at most one path argument and no flags, else exit 2
- Instructions over their limit reject, which ts/cli.ts reports as exit 1

Facts:
- Defaults the repository path to the current directory

## Directory

- [`ts/cli/`](../cli.md)

## Imports

- [`ts/notes/guidance.ts`](../notes/guidance.ts.md)

## Imported by

- [`ts/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `ts/cli/guidance.ts:14-23` |

<a id="interface-run"></a>

**`run`** · `ts/cli/guidance.ts:14-23` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
