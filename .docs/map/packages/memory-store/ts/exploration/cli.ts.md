# `packages/memory-store/ts/exploration/cli.ts`

The `memory-store exploration` command: record problems in a repository, have them checked, settle and report them.

Lets a person or an agent with a shell work on an exploration, a shared collection of problems found in one repository. `brief` and `explain` let a caller run an explainer (an agent that checks, rates and explains findings) without the agent factory: the first prints its request, the second stores its report. Adding and listing go through the finder's tool, so shell and tool give the same answers and refusals.

Consumes:
- The finder's tool, for `add` and `list`
- The library's start, brief, explainer report, overview, report, resolve and reopen functions
- Data for start, add and explain as one JSON object, from `--data` or else from stdin

Provides:
- One invocation as exit code, stdout and stderr, callable in process with the argument list and a stdin reader
- Exit 2 with the usage text for a wrong call, exit 1 for invalid JSON, a refusal or an error of the store
- `explain` exits 1 when a given finding was missed, naming missed and refused ones on stderr; the other outcomes are stored
- `brief` without ids takes the findings due for a check, with `--clean-up` all open ones the user has not reopened
- `settle` and `close` take many findings in one append

Invariants:
- An option a command does not take is refused, not ignored
- Each `explain` call stores under a name of its own, by which `applyExplainerReport` tells a report applied twice from a second clean-up check

Facts:
- Data is one JSON object instead of a flag per field, because a problem holds backticks and quotes that break in a shell
- `explain` takes the report's JSON object, not the agent's whole answer
- `brief` and `explain` need `--commit`
- `list` drops `--all` when a finding id is given, since the tool refuses an id together with other data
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
| [`EXPLORATION_OPTIONS`](#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:50-63` |
| [`runExplorationCli`](#interface-runExplorationCli) | function | ×1 | ×1 | One invocation: `argv` as `memory-store` got it, its first positional `exploration`. | `packages/memory-store/ts/exploration/cli.ts:226-237` |

<a id="interface-EXPLORATION_OPTIONS"></a>

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:50-63` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

<a id="interface-runExplorationCli"></a>

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:226-237` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

One invocation: `argv` as `memory-store` got it, its first positional `exploration`.
