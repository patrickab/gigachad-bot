# `packages/memory-store/ts/exploration/cli.ts`

The `memory-store exploration` command: record problems found in a repository, explain, settle and report them.

Lets a person or an agent with a shell work on an exploration, a shared collection of problems found in one repository. Adding and listing are passed to the library as a finder's request, a finder being who records findings; starting, explaining, settling, closing and reopening call their own library functions.

Consumes:
- The library's answer to a finder's request: `add` and `list` go through it and its refusal becomes the error
- The library's start, explainer request and report, overview, report, resolve and reopen functions
- The agent contract `finding_outcomes`, whose JSON block rules `brief` appends to the explainer's request
- Data for start, add and explain as one JSON object, from `--data` or else from stdin

Provides:
- One invocation as exit code, stdout and stderr, callable in process with the argument list and a stdin reader
- Exit 2 with the usage text for a wrong call, exit 1 for invalid JSON, a refusal or an error of the store
- `settle` and `close` take many findings in one append
- `brief` prints the request to give an explainer, ending with the form of a JSON block answer; `explain` applies the content of that block, each call under a name of its own, so a second clean-up report counts as a new check

Invariants:
- An option a command does not take is refused, not ignored

Facts:
- Data is one JSON object instead of a flag per field, because evidence holds backticks and quotes that break in a shell
- `list` drops `--all` when a finding id is given, so that a finding asked for by id is shown whatever its state
- `brief` and `explain` need `--commit`, the checkout's HEAD when the explainer started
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
| [`EXPLORATION_OPTIONS`](#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:44-57` |
| [`runExplorationCli`](#interface-runExplorationCli) | function | ×1 | ×1 | Runs one invocation; `argv` starts with `exploration`, apart from options. | `packages/memory-store/ts/exploration/cli.ts:214-225` |

<a id="interface-EXPLORATION_OPTIONS"></a>

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:44-57` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

<a id="interface-runExplorationCli"></a>

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:214-225` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

Runs one invocation; `argv` starts with `exploration`, apart from options.
