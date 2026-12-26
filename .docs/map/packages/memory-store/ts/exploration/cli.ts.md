# `packages/memory-store/ts/exploration/cli.ts`

The `memory-store exploration` command: record problems found in a repository, judge, settle and report them.

Lets a person or an agent with a shell work on an exploration, a shared collection of problems found in one repository. Adding, listing and judging go through the same tool that agents get, so shell and tool give the same answers and refusals; settling, closing and reopening have no tool and call the library.

Consumes:
- The exploration plugin's role tools: `add` and `list` act as a finder, `judge` acts as a judge
- The library's start, overview, report, resolve and reopen functions
- Data for start, add and judge as one JSON object, from `--data` or else from stdin

Provides:
- One invocation as exit code, stdout and stderr, callable in process with the argument list and a stdin reader
- Exit 2 with the usage text for a wrong call, exit 1 for invalid JSON, a refusal or an error of the store
- `settle` and `close` take many findings in one append

Invariants:
- An option a command does not take is refused, not ignored

Facts:
- Data is one JSON object instead of a flag per field, because evidence holds backticks and quotes that break in a shell
- `list` drops `--all` when a finding id is given, since the tool refuses an id together with other data
- `judge` needs `--seq`, the sequence number at which `list` last showed the finding
- `settle` needs `--commit` and `--reason`, `close` only `--reason`; changes by them and by `reopen` are recorded as by `cli`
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
| [`EXPLORATION_OPTIONS`](#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:42-55` |
| [`runExplorationCli`](#interface-runExplorationCli) | function | ×1 | ×1 | One invocation: `argv` as `memory-store` got it, its first positional `exploration`. | `packages/memory-store/ts/exploration/cli.ts:193-204` |

<a id="interface-EXPLORATION_OPTIONS"></a>

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:42-55` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

<a id="interface-runExplorationCli"></a>

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:193-204` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

One invocation: `argv` as `memory-store` got it, its first positional `exploration`.
