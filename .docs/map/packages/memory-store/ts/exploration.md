# `packages/memory-store/ts/exploration`

Lets many agents record, check and explain problems they find in a repository, and shows them as a report or a panel.

An exploration is one search through a repository with a goal and a yardstick for what counts; a finding is one problem it turned up, with the lines or commands that show it, proposed first and then confirmed, rejected or marked a duplicate. Finders add findings through a generated agent tool or the shell command `memory-store exploration`. A program that holds agents' whole reports loads findings in batches instead. Beside its verdict a finding can later be marked resolved (fixed, obsolete or dropped) and opened again, through the library or the command.

Starting an exploration creates its memory store, or uses one that is already there, and writes the log for the goal; the log for the findings begins with the first finding. `index.ts` gives the finder its tool and offers the batch functions, which can take the same report twice without adding or changing anything (except that a finding since resolved as fixed or obsolete is added again), and the resolution functions; `cli.ts` is the command line. Writes pass the rules in `records.ts`: a batch of new findings is refused whole when one of them breaks a rule, while in an explainer's report each outcome is applied or left out on its own. Findings stored in an older format keep their lines and are read in the present shape. `report.ts` turns the logs' current state into Markdown, by default without resolved findings in the report, and contains the model-written texts so that they cannot change the structure around them.

What agents notice while working on something else is kept in one more exploration per repository, named `reported`, which the first report or clean-up request creates. `report-tool.ts` defines the tool `report_finding` for it and checks a repository's own categories; it stores nothing and is published on its own, so that any program can offer the tool. `reported.ts` then decides under the log's lock whether a report is a new finding or one more sighting of one held, and computes from the log the numbers per category and which findings are outdated. A repeat of a dropped or rejected finding is answered with the reason and stays closed.

An explainer is a read-only agent that checks findings in the code, rates them and explains the critical and high ones to a person who does not know the code; it is the one that gives findings their verdicts. `explainer.ts` decides which reported findings wait for one, words its request, reads its answer and decides what each outcome does; `index.ts` stores that under the log's lock and keeps a requested clean-up, the second look at all findings of a repository, on the exploration `reported`. Whoever runs the agent keeps the queue; a person or agent with a shell can also run one through `cli.ts`. A finding the user reopened is never closed or merged into another one by it.

`panel.ts` answers what the app's Findings panel shows of a repository's explorations, in sections whose order and scope it alone decides, and dismisses findings from there. Of each finding it tells whether it is explained, waits or could not be explained; what the explainer closed stands in a section of its own with the reason, and a requested clean-up shows as running.

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`cli.ts`](exploration/cli.ts.md)         | The `memory-store exploration` command: record problems found in a repository, judge, settle and report them. |
| [`index.ts`](exploration/index.ts.md)     | Library through which many agents record, check and resolve problems found in one repository, and get a report of them. |
| [`records.ts`](exploration/records.ts.md) | Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep. |
| [`report.ts`](exploration/report.ts.md)   | Renders the findings of a repository search as a Markdown report and as a short overview to decide from. |

## Entry points

- [`packages/memory-store/ts/exploration/index.ts`](exploration/index.ts.md) — Library `memory-store/exploration`

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLORATION_OPTIONS`](exploration/cli.ts.md#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:42-55` |
| [`runExplorationCli`](exploration/cli.ts.md#interface-runExplorationCli) | function | ×1 | ×1 | One invocation: `argv` as `memory-store` got it, its first positional `exploration`. | `packages/memory-store/ts/exploration/cli.ts:193-204` |

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:42-55` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:193-204` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

One invocation: `argv` as `memory-store` got it, its first positional `exploration`.
