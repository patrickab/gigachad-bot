# `packages/memory-store/ts/exploration`

Lets many agents record and judge problems they find in a repository, and renders the findings as a Markdown report.

An exploration is one search through a repository with a goal and a yardstick for what counts; a finding is one problem it turned up, proposed first and then confirmed, rejected or marked a duplicate. Finders add findings and judges settle them, through a generated agent tool or the shell command `memory-store exploration`. A program that holds agents' whole reports loads findings and verdicts in batches instead. Beside its verdict a finding can later be marked resolved (fixed, obsolete or dropped) and opened again, through the library or the command.

Starting an exploration creates its memory store, or uses one that is already there, and writes the log for the goal; the log for the findings begins with the first finding. `index.ts` gives each role its tool and offers the batch functions, which can take the same report twice without adding or changing anything (except that a finding since resolved as fixed or obsolete is added again), and the resolution functions; `cli.ts` is the command line. Writes pass the rules in `records.ts`: a batch of new findings is refused whole when one of them breaks a rule, while in a batch of verdicts each one is applied or refused on its own. `report.ts` turns the logs' current state into Markdown, by default without resolved findings, and contains the model-written texts so that they cannot change the structure around them.

## Boundaries

- Reaches the memory-store core through `ts/plugin-kit.ts`
- Stores and renders only: it starts no agent

## Where to change

- Change which fields a finder or judge may write: `packages/memory-store/ts/exploration/index.ts`
- Add a field to findings, change a rule every finding or verdict must keep, or what counts as resolved: `packages/memory-store/ts/exploration/index.ts`, `packages/memory-store/ts/exploration/records.ts`

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`cli.ts`](exploration/cli.ts.md)         | The `memory-store exploration` command: search a repository for problems, then judge, resolve and report findings. |
| [`index.ts`](exploration/index.ts.md)     | Library through which many agents record, judge and resolve problems found in one repository, and get a report of them. |
| [`records.ts`](exploration/records.ts.md) | Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep. |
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
| [`EXPLORATION_OPTIONS`](exploration/cli.ts.md#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:36-46` |
| [`runExplorationCli`](exploration/cli.ts.md#interface-runExplorationCli) | function | ×1 | ×1 | One invocation: `argv` as `memory-store` got it, its first positional `exploration`. | `packages/memory-store/ts/exploration/cli.ts:166-177` |

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:36-46` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:166-177` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

One invocation: `argv` as `memory-store` got it, its first positional `exploration`.
