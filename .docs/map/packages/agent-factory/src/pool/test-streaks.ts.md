# `packages/agent-factory/src/pool/test-streaks.ts`

Finds tests a task is stuck on: run again and again, slowly, without passing.

Consumes:
- The recorded command facts with their test outcomes; there is no second record

Provides:
- The open streaks per task and test that reached a report, as of their latest report
- A key that tells one report from the next of the same or a later streak

Invariants:
- The result is derived purely from the facts given, in order of their end times

Facts:
- A report is due at every third slow failure in a row
- Slow means the whole command took more than 60 seconds, not the single test
- Any other outcome, including a fast failure, ends the streak
- Commands without a task or without test results do not count

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](core-budget.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StuckTest`](#interface-StuckTest) | type | ×4 | ×6 | A test one task runs again and again without a pass. | `packages/agent-factory/src/pool/test-streaks.ts:12` |
| [`stuckTestKey`](#interface-stuckTestKey) | function | ×3 | ×3 | The key of one report of a streak; the next report of the same streak has another. | `packages/agent-factory/src/pool/test-streaks.ts:41-44` |
| [`stuckTests`](#interface-stuckTests) | function | ×3 | ×3 | The open streaks of `commands` (any tasks, any order) that reached a report, one per task and test. | `packages/agent-factory/src/pool/test-streaks.ts:17-38` |
| [`SLOW_RUN_MS`](#interface-SLOW_RUN_MS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/test-streaks.ts:9` |
| [`STUCK_RUNS`](#interface-STUCK_RUNS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pool/test-streaks.ts:8` |

<a id="interface-StuckTest"></a>

**`StuckTest`** · `packages/agent-factory/src/pool/test-streaks.ts:12` · type · ×4 files · ×6 uses

```ts
export type StuckTest
```

A test one task runs again and again without a pass.

<a id="interface-stuckTestKey"></a>

**`stuckTestKey`** · `packages/agent-factory/src/pool/test-streaks.ts:41-44` · function · ×3 files · ×3 uses

```ts
export function stuckTestKey(stuck: StuckTest): string
```

The key of one report of a streak; the next report of the same streak has another.

<a id="interface-stuckTests"></a>

**`stuckTests`** · `packages/agent-factory/src/pool/test-streaks.ts:17-38` · function · ×3 files · ×3 uses

```ts
export function stuckTests(commands: readonly CommandFact[]): StuckTest[]
```

The open streaks of `commands` (any tasks, any order) that reached a report, one per task and test.

<a id="interface-SLOW_RUN_MS"></a>

**`SLOW_RUN_MS`** · `packages/agent-factory/src/pool/test-streaks.ts:9` · constant · ×0 files · ×0 uses

```ts
export const SLOW_RUN_MS
```

<a id="interface-STUCK_RUNS"></a>

**`STUCK_RUNS`** · `packages/agent-factory/src/pool/test-streaks.ts:8` · constant · ×0 files · ×0 uses

```ts
export const STUCK_RUNS
```
