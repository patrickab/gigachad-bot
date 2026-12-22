# `packages/agent-factory/scripts`

?

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`answer-samples.ts`](scripts/answer-samples.ts.md)               | Writes `src/answer-samples.ts`, the published sample answers of `agent-factory/answer-samples`, from `answerSamples`… |
| [`backfill-wave-tables.ts`](scripts/backfill-wave-tables.ts.md)   | One-time backfill of `Kept.table` (contract agent-table): `bun scripts/backfill-wave-tables.ts`, run once by the… |
| [`changed-tests.ts`](scripts/changed-tests.ts.md)                 | The test gate (`task_gates`, `merge_gates`): runs the test files repo-map says the change can affect (contract… |
| [`migrate-repo-settings.ts`](scripts/migrate-repo-settings.ts.md) | One-time move of the per-repository settings out of the core store (contract factory-yaml-settings): `bun… |
| [`tool-sizes.ts`](scripts/tool-sizes.ts.md)                       | Prints a markdown report of the size of every tool the factory registers, per agent role and for the supervisor. |
| [`waves-list-sample.ts`](scripts/waves-list-sample.ts.md)         | Prints one real `waves.list {origin}` full view as JSON on stdout (contract waves-list-answer, the published sample):… |

## Imports from

- [`packages/agent-factory/src/`](src.md)
- [`packages/agent-factory/src/actions/`](src/actions.md)
- [`packages/agent-factory/src/agents/`](src/agents.md)
- [`packages/agent-factory/src/base/`](src/base.md)
- [`packages/agent-factory/src/pi/`](src/pi.md)
- [`packages/agent-factory/src/plan/`](src/plan.md)
- [`packages/agent-factory/src/task/`](src/task.md)
- [`packages/agent-factory/src/views/`](src/views.md)
- [`packages/agent-factory/src/wave/`](src/wave.md)
