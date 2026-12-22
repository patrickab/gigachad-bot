# `ts/cli/main.ts`

The `memory-store` command line: parses arguments, runs one store call and prints the result.
Entry: The `memory-store` CLI (package bin, `bun ts/cli/main.ts`)

Offers create, ls, read and apply commands over the store API with --root, --brainstorm, --no-ids and --ops options. runCli returns exit code, stdout and stderr without printing so it can be tested; the bottom block prints and sets the exit code when run as the script. Exit codes: 0 success, 1 error (also failed ops), 2 usage.

Consumes:
- ts/store/index.ts
- ts/util.ts (MemoryStoreError)
- Bun.stdin for apply without --ops

Provides:
- runCli(argv, readStdin)
- CliOutput type

Invariants:
- Options foreign to a command are a usage error
- A MemoryStoreError prints `error: <code>: <message>`; other errors are rethrown
- apply with failed ops prints every result line on stdout and exits 1

## Directory

- [`ts/cli/`](../cli.md)

## Imports

- [`ts/store/index.ts`](../store/index.ts.md)
- [`ts/util.ts`](../util.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CliOutput`](#interface-CliOutput) | interface | ×0 | ×0 | What one invocation prints and returns. | `ts/cli/main.ts:10` |
| [`runCli`](#interface-runCli) | function | ×0 | ×0 | One invocation: `argv` without runtime and script; `readStdin` is called only by `apply` without `--ops`. | `ts/cli/main.ts:127-142` |

<a id="interface-CliOutput"></a>

**`CliOutput`** · `ts/cli/main.ts:10` · interface · ×0 files · ×0 uses

```ts
export interface CliOutput
```

What one invocation prints and returns.

<a id="interface-runCli"></a>

**`runCli`** · `ts/cli/main.ts:127-142` · function · ×0 files · ×0 uses

```ts
export async function runCli(
  argv: readonly string[],
  readStdin: () => Promise<string> = () => Bun.stdin.text(),
): Promise<CliOutput>
```

One invocation: `argv` without runtime and script; `readStdin` is called only by `apply` without `--ops`.
