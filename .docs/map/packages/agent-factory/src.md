# `packages/agent-factory/src`

?

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`actions/`](src/actions.md)                      | ? |
| [`agents/`](src/agents.md)                        | ? |
| [`base/`](src/base.md)                            | Shared helpers of the whole factory: commands, git, locks, background processes, settings and the memory store. |
| [`notify/`](src/notify.md)                        | ? |
| [`pi/`](src/pi.md)                                | ? |
| [`plan/`](src/plan.md)                            | Everything about one plan: its brainstorm, approval, architect, branch syncing and landing on the target branch. |
| [`pool/`](src/pool.md)                            | ? |
| [`scenarios/`](src/scenarios.md)                  | ? |
| [`stats/`](src/stats.md)                          | ? |
| [`task/`](src/task.md)                            | ? |
| [`views/`](src/views.md)                          | ? |
| [`wave/`](src/wave.md)                            | The wave runner process: drives one wave through orchestrating, building, review and merge, with its orchestrator turns. |
| [`workspace/`](src/workspace.md)                  | Long-lived worktrees that agents outside the factory work in: opening, syncing, reviewing, landing, releasing. |
| [`agent-call.ts`](src/agent-call.ts.md)           | Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result. |
| [`answer-samples.ts`](src/answer-samples.ts.md)   | Generated sample answers of the factory's published read actions, type-checked against the answer contract. |
| [`answer-shapes.json`](src/answer-shapes.json.md) | Committed snapshot of the JSON shape of each answer the factory publishes to clients, to notice breaking changes. |
| [`answers.ts`](src/answers.ts.md)                 | Defines the data types of the factory's published answers: waves, plans, brainstorms, insights, workspaces, map views. |
| [`cli.ts`](src/cli.ts.md)                         | The `factory` command: runs any factory action from the shell and answers as text or JSON. |
| [`core.ts`](src/core.ts.md)                       | The factory's public programming interface: the one module clients import to run factory actions. |
| [`release.ts`](src/release.ts.md)                 | Promotes, rolls back and reports releases: which built version of the factory this machine actually runs. |
| [`test-preload.ts`](src/test-preload.ts.md)       | Test setup loaded before every test file, keeping tests away from the machine's real factory, memory and systemd. |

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
