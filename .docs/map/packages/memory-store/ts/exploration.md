# `packages/memory-store/ts/exploration`

Lets many agents record and judge problems they find in a repository, and renders the findings as a Markdown report.

An exploration is one run through a repository with a goal and a yardstick; a finding is one problem it turned up, proposed first and then confirmed, rejected or marked a duplicate. Finders add findings and judges settle them, through a generated agent tool or the shell command `memory-store exploration`. A program that holds agents' whole reports, such as the repository map's check, loads findings and verdicts in batches instead.

Starting an exploration creates a memory store with two logs, one for the goal and one for the findings. `index.ts` gives each role its tool and offers the batch functions, which can take the same report twice without adding or changing anything; `cli.ts` runs the tools. Every write passes the rules in `records.ts` under the log's lock; a refused one writes nothing. `report.ts` turns the logs' current state into Markdown and contains each model-written text so that it cannot change the structure around it.

## Boundaries

- Imports the core only through `ts/plugin-kit.ts`, and nothing from `ts/repo_map` or `packages/agent-factory`
- Starts no agent and calls no model

## Where to change

- Change which fields a finder or judge may write: `packages/memory-store/ts/exploration/index.ts`
- Change a rule every finding must keep, or its fields: `packages/memory-store/ts/exploration/records.ts`

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`cli.ts`](exploration/cli.ts.md)         | The `memory-store exploration` command: start a search for problems in a repository, record, judge and report findings. |
| [`index.ts`](exploration/index.ts.md)     | Library through which many agents record and judge problems found in one repository, and get a report of them. |
| [`records.ts`](exploration/records.ts.md) | Defines what an exploration and a finding consist of, and the rules a finding and its verdict must keep. |
| [`report.ts`](exploration/report.ts.md)   | Renders the findings of a repository search as a Markdown report: confirmed ones in full, rejected ones in one line. |

## Entry points

- [`packages/memory-store/ts/exploration/index.ts`](exploration/index.ts.md) — Library `memory-store/exploration`

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLORATION_OPTIONS`](exploration/cli.ts.md#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:28-37` |
| [`runExplorationCli`](exploration/cli.ts.md#interface-runExplorationCli) | function | ×1 | ×1 | One invocation: `argv` as `memory-store` got it, its first positional `exploration`. | `packages/memory-store/ts/exploration/cli.ts:138-149` |

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:28-37` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:138-149` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

One invocation: `argv` as `memory-store` got it, its first positional `exploration`.
