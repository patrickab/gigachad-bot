# `packages/memory-store/ts/exploration/cli.ts`

The `memory-store exploration` command: start a search for problems in a repository, record, judge and report findings.

It lets a person or an agent with a shell work on an exploration, a shared collection of problems found in one repository. Adding, listing and judging go through the same tool that agents get, so shell and tool give the same answers and refusals.

Consumes:
- The exploration plugin's role tools: `add` and `list` act as a finder, `judge` acts as a judge
- Data for start, add and judge as one JSON object, from `--data` or else from stdin

Provides:
- One invocation as exit code, stdout and stderr, which the memory-store command line passes on
- Exit 2 with the usage text for a wrong call, exit 1 for invalid JSON, a refusal of the tool or an error of the store

Invariants:
- An option a command does not take is refused, not ignored

Facts:
- Data is one JSON object instead of a flag per field, because evidence holds backticks and quotes that break in a shell
- `judge` needs `--seq`, the sequence number at which `list` last showed the finding
- Errors other than usage, command and memory-store errors are thrown to the caller
- `-h` or `--help` anywhere in the arguments shows the usage and runs nothing

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/cli/main.ts`](../cli/main.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLORATION_OPTIONS`](#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:28-37` |
| [`runExplorationCli`](#interface-runExplorationCli) | function | ×1 | ×1 | One invocation: `argv` as `memory-store` got it, its first positional `exploration`. | `packages/memory-store/ts/exploration/cli.ts:138-149` |

<a id="interface-EXPLORATION_OPTIONS"></a>

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:28-37` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

<a id="interface-runExplorationCli"></a>

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:138-149` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

One invocation: `argv` as `memory-store` got it, its first positional `exploration`.
