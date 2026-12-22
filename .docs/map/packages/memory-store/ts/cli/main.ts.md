# `packages/memory-store/ts/cli/main.ts`

The memory-store command: parses argv, makes one store call, renders its result.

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
