# `packages/memory-store/ts/cli/main.ts`

The `memory-store` command, with which agents create, list, read and change their file-based memory.
Entry: The `memory-store` command

Each call parses its arguments, makes one call into the store library and prints the result, so agents can use the memory from any shell. Calls of `memory-store exploration` go whole to the exploration plugin's own command line.

Consumes:
- The store library
- The exploration plugin's command line, for every call whose first positional argument is `exploration`
- A JSON list of operations from `--ops` or standard input

Provides:
- Exit codes: 0 success, 1 an error or at least one failed operation, 2 wrong usage
- One result line per operation, also when some of them failed

Invariants:
- Of its own commands only `apply` without `--ops` reads standard input
- An option another command owns is refused as wrong usage

Facts:
- The hand-over to `exploration` is decided before help and option checks, because its options are unknown to the other commands
- Failed operations do not undo the others: the successful ones stay applied although the exit code is 1
- An error that is not the library's own is thrown on and not printed as a normal failure
- `-h` or `--help` anywhere in the arguments prints the usage and does nothing else; with `exploration` it is that plugin's usage

## Directory

- [`packages/memory-store/ts/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/exploration/cli.ts`](../exploration/cli.ts.md)
- [`packages/memory-store/ts/store/index.ts`](../store/index.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CliOutput`](#interface-CliOutput) | interface | ×0 | ×0 | What one invocation prints and returns. | `packages/memory-store/ts/cli/main.ts:14` |
| [`runCli`](#interface-runCli) | function | ×0 | ×0 | One invocation: `argv` without runtime and script; `readStdin` is called only by a command whose data is on no option. | `packages/memory-store/ts/cli/main.ts:139-155` |

<a id="interface-CliOutput"></a>

**`CliOutput`** · `packages/memory-store/ts/cli/main.ts:14` · interface · ×0 files · ×0 uses

```ts
export interface CliOutput
```

What one invocation prints and returns.

<a id="interface-runCli"></a>

**`runCli`** · `packages/memory-store/ts/cli/main.ts:139-155` · function · ×0 files · ×0 uses

```ts
export async function runCli(
  argv: readonly string[],
  readStdin: () => Promise<string> = () => Bun.stdin.text(),
): Promise<CliOutput>
```

One invocation: `argv` without runtime and script; `readStdin` is called only by a command whose data is on no option.
