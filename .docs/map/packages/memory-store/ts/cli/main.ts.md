# `packages/memory-store/ts/cli/main.ts`

The `memory-store` command, with which agents create, list, read and change their file-based memory.
Entry: The `memory-store` command

Each call parses its arguments, makes one call into the store library and prints the result, so agents can use the memory from any shell.

Consumes:
- The store library
- A JSON list of operations from `--ops` or standard input

Provides:
- Exit codes: 0 success, 1 an error or at least one failed operation, 2 wrong usage
- One result line per operation, also when some of them failed

Invariants:
- Standard input is read only by `apply` without `--ops`
- An option another command owns is refused as wrong usage

Facts:
- Failed operations do not undo the others: the successful ones stay applied although the exit code is 1
- An error that is not the library's own is thrown on and not printed as a normal failure
- `-h` or `--help` anywhere in the arguments prints the usage and does nothing else

## Directory

- [`packages/memory-store/ts/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/store/index.ts`](../store/index.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CliOutput`](#interface-CliOutput) | interface | ×0 | ×0 | What one invocation prints and returns. | `packages/memory-store/ts/cli/main.ts:10` |
| [`runCli`](#interface-runCli) | function | ×0 | ×0 | One invocation: `argv` without runtime and script; `readStdin` is called only by `apply` without `--ops`. | `packages/memory-store/ts/cli/main.ts:127-142` |

<a id="interface-CliOutput"></a>

**`CliOutput`** · `packages/memory-store/ts/cli/main.ts:10` · interface · ×0 files · ×0 uses

```ts
export interface CliOutput
```

What one invocation prints and returns.

<a id="interface-runCli"></a>

**`runCli`** · `packages/memory-store/ts/cli/main.ts:127-142` · function · ×0 files · ×0 uses

```ts
export async function runCli(
  argv: readonly string[],
  readStdin: () => Promise<string> = () => Bun.stdin.text(),
): Promise<CliOutput>
```

One invocation: `argv` without runtime and script; `readStdin` is called only by `apply` without `--ops`.
