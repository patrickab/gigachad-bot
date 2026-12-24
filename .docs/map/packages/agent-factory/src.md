# `packages/agent-factory/src`

Source of the agent factory, which has coding agents build changes in the background, checks them and merges them.

People, supervising agent sessions and other apps hand work to the factory and get back reviewed, merged changes. Work comes in three sizes: a task is one agent's change on its own branch, a wave is a group of tasks that lands together, and a plan is several waves built in parallel. The files at the top level are the ways in, the published answer types and the release script.

A command enters through the shell (`cli.ts`), a program's import (`core.ts`) or a tool call of an agent thread (`agent-call.ts`). The first two run it through the shared table of commands in `actions/`, which checks the parameters and hands over to `task/`, `wave/`, `plan/` or `workspace/`. Those start detached background processes that lease a work folder from `pool/`, run agents through `agents/` and land the result after its checks. Progress lives in logs and records on disk, not in a process, so work whose process died can be picked up or reported from there. `notify/` then tells the session that started the work what happened, and `views/` words it the same way for every surface.

## Boundaries

- Outside programs import only `core.ts` and the answer types in `answers.ts`, which itself imports nothing
- Removing or retyping a field of a published answer requires a raised version of that answer
- The machine runs the promoted release, not this source: a landed change takes effect only after a promotion

## Where to change

- Add or change a factory command: `packages/agent-factory/src/actions`
- Change the data other apps read from the factory: `packages/agent-factory/src/answers.ts`, `packages/agent-factory/src/views`
- Change what is checked before or after a merge: `packages/agent-factory/src/task`
- Change which tools or prompts an agent role gets: `packages/agent-factory/src/agents`, `packages/agent-factory/src/pi`
- Change how a new factory version is put into use or rolled back: `packages/agent-factory/src/release.ts`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`actions/`](src/actions.md)                      | Defines every command of the agent factory, and the single tool through which agents call those offered to their role. |
| [`agents/`](src/agents.md)                        | Prepares, runs and records the factory's agents: their prompts, tools and scouts, and what each one cost. |
| [`base/`](src/base.md)                            | Shared groundwork of the whole factory: running commands, git, locks, background processes, settings and stored facts. |
| [`notify/`](src/notify.md)                        | Decides what news of background factory work each supervising session is told, and ties its decisions to that news. |
| [`pi/`](src/pi.md)                                | Connects the agent factory to Pi, the coding agent it runs on: the tools, hooks and terminal views of its sessions. |
| [`plan/`](src/plan.md)                            | Carries a plan from its brainstorm through approval and building to landing on the repository's target branch. |
| [`pool/`](src/pool.md)                            | Shares the machine's limited resources among factory agents: work folders, test and gate runs, and running apps. |
| [`scenarios/`](src/scenarios.md)                  | Test support for running the whole agent factory end to end with real git and Pi, and only the language model faked. |
| [`stats/`](src/stats.md)                          | Measures the factory's work: cost, time, tokens and failures per agent role, task and plan, as statistics and reports. |
| [`task/`](src/task.md)                            | Carries one factory task from launch through its agent's work, checks and review to the merge into its target branch. |
| [`views/`](src/views.md)                          | Turns the factory's recorded state into what people and agents see: answers, cards, the work tree and agents table. |
| [`wave/`](src/wave.md)                            | Runs waves: groups of coding tasks that share one branch and are planned, built, reviewed and landed together. |
| [`workspace/`](src/workspace.md)                  | Gives agents outside the factory a long-lived branch and folder, keeps it current, reviews it and lands it. |
| [`agent-call.ts`](src/agent-call.ts.md)           | Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result. |
| [`answer-samples.ts`](src/answer-samples.ts.md)   | Generated sample answers of the factory's published read actions, type-checked against the answer contract. |
| [`answer-shapes.json`](src/answer-shapes.json.md) | Committed snapshot of the JSON shape of each answer the factory publishes to clients, to notice breaking changes. |
| [`answers.ts`](src/answers.ts.md)                 | Defines the data types of the factory's published answers: waves, plans, brainstorms, insights, workspaces, map views. |
| [`cli.ts`](src/cli.ts.md)                         | The `factory` command: runs any factory action from the shell and answers as text or JSON. |
| [`core.ts`](src/core.ts.md)                       | The factory's public programming interface: the one module clients import to run factory actions. |
| [`release.ts`](src/release.ts.md)                 | Promotes, rolls back and reports releases: which built version of the factory this machine actually runs. |
| [`test-preload.ts`](src/test-preload.ts.md)       | Test setup loaded before every test file: keeps tests off the machine's real factory and removes what they leave behind. |

## Entry points

- [`packages/agent-factory/src/agent-call.ts`](src/agent-call.ts.md) — One factory tool call of an engine thread, started by the tool server
- [`packages/agent-factory/src/cli.ts`](src/cli.ts.md) — The `factory` command line
- [`packages/agent-factory/src/release.ts`](src/release.ts.md) — Release script: `bun src/release.ts promote | rollback | status <repo>`

## Imports from

- [`packages/harness-bridge/src/pi/`](../harness-bridge/src/pi.md)

## Imported by

- [`packages/agent-factory/scripts/`](scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnswerShapes`](src/views/view-fixtures.ts.md#interface-AnswerShapes) | type | ×1 | ×1 | The shape file `answer-shapes.json`: one shape per action. | `packages/agent-factory/src/views/view-fixtures.ts:527` |
| [`CommandRunner`](src/base/run.ts.md#interface-CommandRunner) | class | ×1 | ×1 |  | `packages/agent-factory/src/base/run.ts:174-204` |
| [`SCENARIOS_DIR`](src/release.ts.md#interface-SCENARIOS_DIR) | constant | ×1 | ×1 | The end-to-end scenario tests, relative to the repository. | `packages/agent-factory/src/release.ts:174` |
| [`answerSamples`](src/views/view-fixtures.ts.md#interface-answerSamples) | function | ×1 | ×1 | One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces. | `packages/agent-factory/src/views/view-fixtures.ts:512-522` |
| [`regeneratedShapes`](src/views/view-fixtures.ts.md#interface-regeneratedShapes) | function | ×1 | ×1 | The shape file after regenerating it from the samples' shapes (contract `answer-version`): | `packages/agent-factory/src/views/view-fixtures.ts:558-566` |
| [`rerunsTrailer`](src/task/gates.ts.md#interface-rerunsTrailer) | function | ×1 | ×1 | The trailer line of a step that reran `flaky` (passed then) and `reran` (failed again) itself; null when it reran… | `packages/agent-factory/src/task/gates.ts:104-106` |
| [`sampleShapes`](src/views/view-fixtures.ts.md#interface-sampleShapes) | function | ×1 | ×1 | The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own. | `packages/agent-factory/src/views/view-fixtures.ts:546-550` |

**`AnswerShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:527` · type · ×1 files · ×1 uses

```ts
export type AnswerShapes
```

The shape file `answer-shapes.json`: one shape per action.

**`CommandRunner`** · `packages/agent-factory/src/base/run.ts:174-204` · class · ×1 files · ×1 uses

```ts
export class CommandRunner
```

**`SCENARIOS_DIR`** · `packages/agent-factory/src/release.ts:174` · constant · ×1 files · ×1 uses

```ts
export const SCENARIOS_DIR
```

The end-to-end scenario tests, relative to the repository.

**`answerSamples`** · `packages/agent-factory/src/views/view-fixtures.ts:512-522` · function · ×1 files · ×1 uses

```ts
export function answerSamples(): AnswerSamples
```

One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces.

**`regeneratedShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:558-566` · function · ×1 files · ×1 uses

```ts
export function regeneratedShapes(committed: AnswerShapes, fresh: AnswerShapes): AnswerShapes
```

The shape file after regenerating it from the samples' shapes (contract `answer-version`):
- Same version: the committed paths stay as they are, so a removed or retyped path keeps failing the check; new paths are added
- Raised version, or an action not committed yet: the samples' shape replaces the entry
- Lowered version: refused

**`rerunsTrailer`** · `packages/agent-factory/src/task/gates.ts:104-106` · function · ×1 files · ×1 uses

```ts
export function rerunsTrailer(flaky: readonly string[], reran: readonly string[]): string | null
```

The trailer line of a step that reran `flaky` (passed then) and `reran` (failed again) itself; null when it reran nothing.

**`sampleShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:546-550` · function · ×1 files · ×1 uses

```ts
export function sampleShapes(samples: AnswerSamples): AnswerShapes
```

The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own.
